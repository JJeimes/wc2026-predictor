
import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
from scipy.stats import poisson
from itertools import product
from datetime import datetime
import hashlib

DB_PATH = "wc2026.db"

# ── Configuração da página ─────────────────────────────────────────────
st.set_page_config(
    page_title="WC2026 Predictor",
    page_icon="⚽",
    layout="wide"
)

st.markdown("""
<style>
.prob-box { padding:12px; border-radius:8px; text-align:center; }
.metric-label { font-size:11px; color:#888; margin-bottom:4px; }
.metric-value { font-size:22px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ── Funções de dados ───────────────────────────────────────────────────
@st.cache_data
def load_teams():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("""
        SELECT t.*, s.final_score, s.elo_score, s.form_score, s.cohesion_score
        FROM teams t
        LEFT JOIN team_strength s ON t.team_id = s.team_id
        WHERE s.match_context = 'group_1_v2'
    """, conn)
    conn.close()
    return df

@st.cache_data
def load_qual_probs():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("""
        SELECT q.*, t.name, t.group_code, t.confederation
        FROM qualification_probs q
        JOIN teams t ON q.team_id = t.team_id
        ORDER BY t.group_code, q.p_qualify DESC
    """, conn)
    conn.close()
    return df

def load_adjustments(match_id):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"""
        SELECT * FROM analyst_adjustments
        WHERE match_id = '{match_id}'
        ORDER BY timestamp DESC
    """, conn)
    conn.close()
    return df

def save_adjustment(match_id, factors, probs_before, probs_after, notes, tags, confidence):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    for factor, vals in factors.items():
        if vals["magnitude"] != 0:
            c.execute("""
                INSERT INTO analyst_adjustments
                (match_id, timestamp, factor, direction, magnitude,
                 prob_home_before, prob_draw_before, prob_away_before,
                 prob_home_after,  prob_draw_after,  prob_away_after,
                 notes, tags, confidence)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                match_id, datetime.now().isoformat(),
                factor, vals["direction"], vals["magnitude"],
                probs_before[0], probs_before[1], probs_before[2],
                probs_after[0],  probs_after[1],  probs_after[2],
                notes, ", ".join(tags), confidence
            ))
    conn.commit()
    conn.close()

def dixon_coles_wdl(score_h, score_a, home_adv=1.0, rho=-0.13, max_goals=8):
    lam = (0.5 + 1.3 * score_h / 100) * home_adv
    mu  =  0.5 + 1.3 * score_a / 100
    matrix = np.zeros((max_goals+1, max_goals+1))
    for i, j in product(range(max_goals+1), range(max_goals+1)):
        tau_val = 1.0
        if   i==0 and j==0: tau_val = max(0.01, 1 - lam*mu*rho)
        elif i==0 and j==1: tau_val = max(0.01, 1 + lam*rho)
        elif i==1 and j==0: tau_val = max(0.01, 1 + mu*rho)
        elif i==1 and j==1: tau_val = max(0.01, 1 - rho)
        matrix[i,j] = tau_val * poisson.pmf(i,lam) * poisson.pmf(j,mu)
    matrix /= matrix.sum()
    return {
        "p_home": float(np.sum(np.tril(matrix,-1))),
        "p_draw": float(np.sum(np.diag(matrix))),
        "p_away": float(np.sum(np.triu(matrix, 1))),
        "xg_h"  : round(lam,2),
        "xg_a"  : round(mu, 2),
    }

def apply_adjustments(p_home, p_draw, p_away, adjustments):
    dh = sum(adjustments.get(k, 0) for k in ["injury_away","motiv","news"])
    da = sum(adjustments.get(k, 0) for k in ["injury_home"])
    rivalry_effect = adjustments.get("rivalry", 0) * 0.015

    new_h = max(0.05, min(0.90, p_home + dh - rivalry_effect))
    new_a = max(0.05, min(0.90, p_away + da - rivalry_effect))
    new_d = max(0.05, min(0.50, p_draw + rivalry_effect * 2))
    total = new_h + new_d + new_a
    return new_h/total, new_d/total, new_a/total

# ── Sidebar ────────────────────────────────────────────────────────────
st.sidebar.title("⚽ WC2026 Predictor")
page = st.sidebar.radio("Navegação", [
    "Probabilidades de Qualificação",
    "Análise de Jogo",
    "Rankings de Força",
])
st.sidebar.markdown("---")
st.sidebar.caption(f"Última actualização: {datetime.today().strftime('%d/%m/%Y')}")

teams_df = load_teams()
qual_df  = load_qual_probs()

# ══════════════════════════════════════════════════════════════════════
if page == "Probabilidades de Qualificação":
    st.title("Probabilidades de Qualificação — Fase de Grupos")
    st.caption("Monte Carlo 50.000 simulações · Modelo Dixon-Coles com ajuste de confederação")

    for grp in sorted(qual_df["group_code"].unique()):
        st.subheader(f"Grupo {grp}")
        g = qual_df[qual_df["group_code"] == grp].reset_index(drop=True)

        cols = st.columns(4)
        for i, (_, row) in enumerate(g.iterrows()):
            with cols[i]:
                pq = row["p_qualify"]
                color = "#1D9E75" if pq >= 0.70 else "#BA7517" if pq >= 0.50 else "#E24B4A"
                st.markdown(f"""
                    <div class="prob-box" style="background:{color}18;border:1px solid {color}40">
                        <div class="metric-label">{row["confederation"]}</div>
                        <div class="metric-value" style="color:{color}">{pq:.0%}</div>
                        <div style="font-size:13px;font-weight:500">{row["name"]}</div>
                        <div style="font-size:11px;color:#888;margin-top:4px">
                            1º {row["p_group_winner"]:.0%} · 2º {row["p_top_third"]:.0%}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        st.markdown("---")

# ══════════════════════════════════════════════════════════════════════
elif page == "Análise de Jogo":
    st.title("Análise de Jogo — Probabilidades W/D/L")

    col1, col2 = st.columns(2)
    with col1:
        group_sel = st.selectbox("Grupo", sorted(teams_df["group_code"].unique()))
    
    group_teams = teams_df[teams_df["group_code"] == group_sel]
    team_names  = group_teams["name"].tolist()

    with col1:
        home_sel = st.selectbox("Equipa casa", team_names, index=0)
    with col2:
        away_opts = [t for t in team_names if t != home_sel]
        away_sel  = st.selectbox("Equipa fora", away_opts, index=0)

    home_row = group_teams[group_teams["name"] == home_sel].iloc[0]
    away_row = group_teams[group_teams["name"] == away_sel].iloc[0]

    match_num = st.selectbox("Jogo nº (fase do torneio)", [1, 2, 3], index=0)
    phase_label = {1:"Jogo 1 — estreia", 2:"Jogo 2 — grupo", 3:"Jogo 3 — decisivo"}
    st.caption(phase_label[match_num])

    home_adv = 1.08 if home_row["is_host"] else 1.0
    base = dixon_coles_wdl(home_row["final_score"], away_row["final_score"], home_adv)

    st.markdown("---")
    st.subheader("Probabilidades base do modelo")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric(f"{home_sel} vence", f"{base['p_home']:.1%}")
    with c2:
        st.metric("Empate", f"{base['p_draw']:.1%}")
    with c3:
        st.metric(f"{away_sel} vence", f"{base['p_away']:.1%}")
    with c4:
        st.metric("xG casa", base["xg_h"])
    with c5:
        st.metric("xG fora", base["xg_a"])

    # Breakdown de scores
    with st.expander("Ver breakdown dos scores"):
        d = {
            "Componente": ["Elo", "Forma", "Coesão", "Score final"],
            home_sel: [
                f"{home_row['elo_score']:.1f}",
                f"{home_row['form_score']:.1f}",
                f"{home_row['cohesion_score']:.1f}",
                f"{home_row['final_score']:.1f}",
            ],
            away_sel: [
                f"{away_row['elo_score']:.1f}",
                f"{away_row['form_score']:.1f}",
                f"{away_row['cohesion_score']:.1f}",
                f"{away_row['final_score']:.1f}",
            ],
        }
        st.dataframe(pd.DataFrame(d), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Ajustes do analista")

    adj = {}
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f"**Lesão/ausência {home_sel}**")
        adj["injury_home"] = st.slider(
            "Impacto (0 = sem lesão, -3 = titular chave fora)",
            -3, 0, 0, key="inj_h") * 0.04

        st.markdown(f"**Lesão/ausência {away_sel}**")
        adj["injury_away"] = st.slider(
            "Impacto", -3, 0, 0, key="inj_a") * 0.04

        st.markdown("**Carga emocional / rivalidade**")
        adj["rivalry"] = st.slider(
            "0 = neutro, 2 = alta rivalidade", 0, 2, 0, key="riv")

    with col_b:
        st.markdown(f"**Motivação diferencial (+ favorece {home_sel})**")
        adj["motiv"] = st.slider(
            "Motivação", -2, 2, 0, key="mot") * 0.02

        st.markdown("**Notícia de última hora**")
        adj["news"] = st.slider(
            f"- penaliza {home_sel} / + beneficia {home_sel}",
            -3, 3, 0, key="news") * 0.02

        st.markdown("**Rotação prevista**")
        rot_h = st.slider(f"{home_sel} rota plantel", -2, 0, 0, key="roth") * 0.03
        rot_a = st.slider(f"{away_sel} rota plantel", -2, 0, 0, key="rota") * 0.03
        adj["injury_home"] += rot_h
        adj["injury_away"] += rot_a

    ph, pd_val, pa = apply_adjustments(
        base["p_home"], base["p_draw"], base["p_away"], adj)

    st.markdown("---")
    st.subheader("Probabilidades ajustadas")
    cc1, cc2, cc3 = st.columns(3)

    def delta_str(v_new, v_base):
        d = v_new - v_base
        return f"{d:+.1%}" if abs(d) > 0.005 else "—"

    with cc1:
        st.metric(f"{home_sel} vence", f"{ph:.1%}",
                  delta_str(ph, base["p_home"]))
    with cc2:
        st.metric("Empate", f"{pd_val:.1%}",
                  delta_str(pd_val, base["p_draw"]))
    with cc3:
        st.metric(f"{away_sel} vence", f"{pa:.1%}",
                  delta_str(pa, base["p_away"]))

    # Tags e notas
    st.markdown("**Tags de contexto**")
    tag_opts = ["lesão confirmada","plantel rotado","alta rivalidade",
                "pressão eliminação","sem pressão","conflito interno",
                "condições difíceis","altitude"]
    tags_sel = st.multiselect("Selecciona tags relevantes", tag_opts)

    notes = st.text_area("Notas do analista", placeholder=(
        "Descreve o contexto desta análise — o que motivou os ajustes..."))

    confidence = st.select_slider(
        "Confiança nesta análise",
        options=["muito baixa","baixa","média","alta","muito alta"],
        value="média")

    match_id = f"{home_row['team_id']}v{away_row['team_id']}"

    if st.button("Guardar ajuste", type="primary"):
        factors = {
            "injury_home": {"magnitude": adj["injury_home"], "direction": "neg"},
            "injury_away": {"magnitude": adj["injury_away"], "direction": "neg"},
            "motiv"      : {"magnitude": adj["motiv"],       "direction": "neu"},
            "rivalry"    : {"magnitude": adj["rivalry"],     "direction": "neu"},
            "news"       : {"magnitude": adj["news"],        "direction": "neu"},
        }
        save_adjustment(
            match_id, factors,
            [base["p_home"], base["p_draw"], base["p_away"]],
            [ph, pd_val, pa],
            notes, tags_sel,
            {"muito baixa":1,"baixa":2,"média":3,"alta":4,"muito alta":5}[confidence]
        )
        st.success("Ajuste guardado com sucesso!")
        st.balloons()

    # Histórico de ajustes
    st.markdown("---")
    st.subheader("Histórico de ajustes")
    adj_hist = load_adjustments(match_id)
    if len(adj_hist) == 0:
        st.caption("Sem ajustes registados para este jogo.")
    else:
        st.dataframe(
            adj_hist[["timestamp","factor","magnitude",
                       "prob_home_before","prob_home_after","notes","confidence"]],
            use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════
elif page == "Rankings de Força":
    st.title("Rankings de Força — Todos os Grupos")
    st.caption("Score composto: Elo (35%) + Forma (25%) + Coesão (20%) + Caps (15%) + Fadiga (5%)")

    for grp in sorted(teams_df["group_code"].unique()):
        g = teams_df[teams_df["group_code"]==grp].sort_values(
            "final_score", ascending=False)
        st.subheader(f"Grupo {grp}")
        cols = st.columns(4)
        for i, (_, row) in enumerate(g.iterrows()):
            with cols[i]:
                score = row["final_score"] or 0
                color = ("#1D9E75" if score >= 65 else
                         "#BA7517" if score >= 45 else "#E24B4A")
                st.markdown(f"""
                    <div class="prob-box"
                         style="background:{color}15;border:1px solid {color}30">
                        <div class="metric-value" style="color:{color};font-size:28px">
                            {score:.0f}
                        </div>
                        <div style="font-size:13px;font-weight:500;margin-top:4px">
                            {row["name"]}
                        </div>
                        <div style="font-size:10px;color:#888">
                            {row["confederation"]}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        st.markdown("---")
