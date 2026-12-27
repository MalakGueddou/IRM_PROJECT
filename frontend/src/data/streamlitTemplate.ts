export const STREAMLIT_APP_PY = `"""
Brain MRI Compression Studio — Streamlit (design fidèle sans backend séparé)
Pages : Studio | Résultats | Évaluation

Lancement :
    pip install -r requirements.txt
    streamlit run app.py
"""

from io import BytesIO
from pathlib import Path
import base64
import time
import zlib
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Brain MRI Compression Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Visuels optionnels dans assets/ à côté de app.py
ASSETS_DIR = Path("assets")
EMBLEM_PATH = ASSETS_DIR / "brain_3d_emblem.jpg"
HERO_BRAIN_PATH = ASSETS_DIR / "brain_glass_hero_transparent.png"
BACKDROP_PATH = ASSETS_DIR / "studio_3d_backdrop.jpg"

bg_css = ""
if BACKDROP_PATH.exists():
    b64_bg = base64.b64encode(BACKDROP_PATH.read_bytes()).decode()
    bg_css = f'url("data:image/jpeg;base64,{b64_bg}") center/cover fixed,'

# Design fidèle : polices exactes, barre latérale verre, cartes translucides, chrome Streamlit masqué
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
    }}
    h1, h2.display-title, .brand-title {{
        font-family: 'Fraunces', Georgia, serif !important;
        letter-spacing: -0.02em;
    }}
    code, .mono, div[data-testid="stMetricValue"] {{
        font-family: 'IBM Plex Mono', monospace !important;
    }}

    /* Masquer les barres superflues de Streamlit */
    #MainMenu, footer, header[data-testid="stHeader"] {{
        visibility: hidden;
        height: 0;
    }}

    /* Arrière-plan 3D violet / turquoise */
    .stApp {{
        background:
            radial-gradient(circle at 12% 10%, rgba(124,58,237,0.24), transparent 42%),
            radial-gradient(circle at 90% 90%, rgba(45,212,191,0.20), transparent 44%),
            linear-gradient(135deg, rgba(7,8,24,0.52), rgba(6,9,22,0.58)),
            {bg_css}
            #070818;
        color: #F1F5F9;
    }}
    .block-container {{
        max-width: 1140px;
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
    }}

    /* Barre latérale fixe en verre sombre */
    section[data-testid="stSidebar"] {{
        background: rgba(9, 11, 28, 0.82) !important;
        backdrop-filter: blur(22px);
        -webkit-backdrop-filter: blur(22px);
        border-right: 1px solid rgba(255, 255, 255, 0.10);
        min-height: 100vh;
    }}
    section[data-testid="stSidebar"] img {{
        border-radius: 9999px;
        border: 1px solid rgba(196, 181, 253, 0.25);
        box-shadow: 0 14px 34px -12px rgba(124, 58, 237, 0.55);
        margin: 0 auto;
        display: block;
    }}
    .brand-title {{
        text-align: center;
        color: #FFFFFF;
        font-size: 1.08rem;
        font-weight: 500;
        line-height: 1.3;
        margin: 0.65rem 0 1.25rem;
        padding-bottom: 1.15rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.10);
    }}

    /* Boutons de navigation du menu latéral */
    section[data-testid="stSidebar"] div[role="radiogroup"] {{
        gap: 0.45rem;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 12px;
        padding: 0.62rem 0.9rem;
        color: #94A3B8;
        font-size: 0.9rem;
        font-weight: 500;
        transition: all 0.18s ease;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        background: rgba(255, 255, 255, 0.06);
        color: #FFFFFF;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
        background: rgba(139, 92, 246, 0.22);
        border-color: rgba(167, 139, 250, 0.36);
        color: #FFFFFF;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] input {{
        display: none;
    }}

    /* Cartes KPI translucides */
    div[data-testid="stMetric"] {{
        background: rgba(11, 13, 29, 0.72);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(196, 181, 253, 0.16);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 18px 42px -20px rgba(0, 0, 0, 0.65);
    }}
    div[data-testid="stMetricLabel"] {{
        color: #94A3B8 !important;
        font-size: 0.78rem !important;
    }}
    div[data-testid="stMetricValue"] {{
        color: #FFFFFF !important;
        font-size: 1.35rem !important;
        font-weight: 600 !important;
    }}

    /* Conteneurs en verre sombre */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(11, 13, 29, 0.72);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(196, 181, 253, 0.15) !important;
        border-radius: 18px !important;
        padding: 1.15rem !important;
        box-shadow: 0 18px 42px -20px rgba(0, 0, 0, 0.65);
    }}

    /* Zone d'importation épurée */
    section[data-testid="stFileUploaderDropzone"] {{
        background: rgba(6, 7, 18, 0.58) !important;
        border: 1px dashed rgba(255, 255, 255, 0.22) !important;
        border-radius: 14px !important;
        padding: 2rem 1rem !important;
    }}
    section[data-testid="stFileUploaderDropzone"]:hover {{
        border-color: rgba(167, 139, 250, 0.65) !important;
    }}

    /* Boutons primaires violets */
    .stButton > button, .stDownloadButton > button {{
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        background: rgba(255, 255, 255, 0.06) !important;
        color: #F1F5F9 !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
    }}
    .stDownloadButton > button[kind="primary"], .stButton > button[kind="primary"] {{
        background: #7C3AED !important;
        border-color: #7C3AED !important;
        color: #FFFFFF !important;
    }}
    .eyebrow {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #5EEAD4;
        margin-bottom: 0.45rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def pixel_unshuffle_2x(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    return img.reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2)


def pixel_shuffle_2x(t: np.ndarray) -> np.ndarray:
    _, h, w = t.shape
    return t.reshape(2, 2, h, w).transpose(2, 0, 3, 1).reshape(h * 2, w * 2)


def double_unshuffle(img_u8: np.ndarray) -> np.ndarray:
    step1 = pixel_unshuffle_2x(img_u8)
    return np.concatenate([pixel_unshuffle_2x(c) for c in step1], axis=0)


def double_shuffle(t: np.ndarray) -> np.ndarray:
    step1 = np.stack([pixel_shuffle_2x(t[i * 4:(i + 1) * 4]) for i in range(4)], axis=0)
    return pixel_shuffle_2x(step1)


def compute_metrics(orig_u8: np.ndarray, recon_u8: np.ndarray, threshold: float = 0.05) -> dict:
    a = orig_u8.astype(np.float32) / 255.0
    b = recon_u8.astype(np.float32) / 255.0
    mask = a > threshold
    diff_u8 = np.abs(orig_u8.astype(np.int16) - recon_u8.astype(np.int16))
    mse_full = float(np.mean((a - b) ** 2))
    mse_brain = float(np.mean((a[mask] - b[mask]) ** 2)) if np.any(mask) else 0.0
    psnr_full = float("inf") if mse_full == 0 else float(10 * np.log10(1.0 / mse_full))
    psnr_brain = float("inf") if mse_brain == 0 else float(10 * np.log10(1.0 / mse_brain))

    def ssim_simple(x: np.ndarray, y: np.ndarray) -> float:
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mx, my = float(x.mean()), float(y.mean())
        vx, vy = float(x.var()), float(y.var())
        cov = float(((x - mx) * (y - my)).mean())
        return ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))

    return {
        "mse_full": mse_full,
        "mse_brain": mse_brain,
        "mae": float(diff_u8.mean()),
        "max_diff": int(diff_u8.max()),
        "psnr_full": psnr_full,
        "psnr_brain": psnr_brain,
        "ssim_full": ssim_simple(a, b),
        "ssim_brain": ssim_simple(a[mask], b[mask]) if np.any(mask) else 1.0,
        "brain_ratio": float(mask.mean()),
    }


def compress_and_reconstruct(img_u8: np.ndarray) -> tuple[np.ndarray, bytes, float, float]:
    t0 = time.perf_counter()
    t = double_unshuffle(img_u8)
    A, B = t[:8], t[8:]
    residual = np.bitwise_xor(B, A)
    stream = zlib.compress(np.concatenate([A, residual], axis=0).tobytes(), level=6)
    enc_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    dec = np.frombuffer(zlib.decompress(stream), dtype=np.uint8).reshape(16, 32, 32)
    recA, recRes = dec[:8], dec[8:]
    recon_u8 = double_shuffle(np.concatenate([recA, np.bitwise_xor(recRes, recA)], axis=0))
    dec_ms = (time.perf_counter() - t1) * 1000
    return recon_u8, stream, enc_ms, dec_ms


# Menu latéral épuré (3 pages)
if EMBLEM_PATH.exists():
    st.sidebar.image(str(EMBLEM_PATH), width=116)
st.sidebar.markdown('<div class="brand-title">Brain MRI Compression Studio</div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", ["Studio", "Résultats", "Évaluation"], label_visibility="collapsed")

if "uploaded_img" not in st.session_state:
    st.session_state["uploaded_img"] = None
if "uploaded_name" not in st.session_state:
    st.session_state["uploaded_name"] = ""
if "history" not in st.session_state:
    st.session_state["history"] = []

if page == "Studio":
    # Titre posé directement sur l'arrière-plan + cerveau 3D transparent sans fond noir
    col_h1, col_h2 = st.columns([1.45, 1], vertical_alignment="center")
    with col_h1:
        st.markdown('<div class="eyebrow">Compression sans perte · 128 × 128</div>', unsafe_allow_html=True)
        st.markdown('<h1 style="margin:0;color:#FFFFFF;font-size:2.6rem;line-height:1.1;">Studio de compression IRM</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p style="color:#CBD5E1;font-size:0.98rem;line-height:1.6;margin-top:0.8rem;max-width:520px;">'
            'Importez une coupe IRM pour mesurer immédiatement le taux de compression, la reconstruction, '
            'la perte et la différence exacte avec l’image originale.</p>',
            unsafe_allow_html=True,
        )
    with col_h2:
        if HERO_BRAIN_PATH.exists():
            st.image(str(HERO_BRAIN_PATH), width=320)

    st.write("")

    if st.session_state["uploaded_img"] is None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Taille originale", "—")
        k2.metric("Taille compressée", "—")
        k3.metric("Taux de compression", "—")
        k4.metric("Perte de reconstruction", "—")

        st.write("")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.markdown("**Image originale**")
                uploaded = st.file_uploader(
                    "Importer une photo (PNG, JPG, WebP ou .npy)",
                    type=["npy", "png", "jpg", "jpeg", "webp"],
                    key="mri_uploader",
                )
                if uploaded is not None:
                    if uploaded.name.endswith(".npy"):
                        arr = np.load(uploaded).astype(np.float32)
                        if arr.max() > 1.0:
                            arr /= 255.0
                        img_pil = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((128, 128))
                    else:
                        img_pil = Image.open(uploaded).convert("L").resize((128, 128))
                    orig_u8 = np.array(img_pil, dtype=np.uint8)
                    recon_tmp, s_tmp, _, _ = compress_and_reconstruct(orig_u8)
                    m_tmp = compute_metrics(orig_u8, recon_tmp)
                    st.session_state["uploaded_img"] = orig_u8
                    st.session_state["uploaded_name"] = uploaded.name
                    st.session_state["history"].insert(0, {
                        "Fichier": uploaded.name,
                        "Originale (o)": int(orig_u8.nbytes),
                        "Compressée (o)": len(s_tmp),
                        "Réduction (%)": round((1 - len(s_tmp) / orig_u8.nbytes) * 100, 1),
                        "Perte MSE": round(m_tmp["mse_full"], 6),
                        "SSIM cerveau": round(m_tmp["ssim_brain"], 4),
                        "Diff max": m_tmp["max_diff"],
                    })
                    st.rerun()
        with c2:
            with st.container(border=True):
                st.markdown("**Image reconstruite**")
                st.markdown(
                    '<div style="height:190px;display:flex;align-items:center;justify-content:center;'
                    'border-radius:12px;background:rgba(6,7,18,0.45);border:1px solid rgba(255,255,255,0.08);'
                    'color:#94A3B8;font-size:0.84rem;text-align:center;padding:1rem;">'
                    'L’image reconstruite et sa carte de différence s’afficheront ici automatiquement.</div>',
                    unsafe_allow_html=True,
                )
    else:
        orig_u8 = st.session_state["uploaded_img"]
        recon_u8, stream, enc_ms, dec_ms = compress_and_reconstruct(orig_u8)
        m = compute_metrics(orig_u8, recon_u8)
        raw_bytes = int(orig_u8.nbytes)
        comp_bytes = len(stream)
        saved_bytes = max(0, raw_bytes - comp_bytes)
        reduction = (1 - comp_bytes / raw_bytes) * 100
        ratio = raw_bytes / comp_bytes if comp_bytes > 0 else 1.0
        bpp = (comp_bytes * 8) / (128 * 128)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Taille originale", f"{raw_bytes} o")
        k2.metric("Taille compressée", f"{comp_bytes} o")
        k3.metric("Taux de compression", f"{reduction:.1f} %")
        k4.metric("Perte (MSE)", "0,0000" if m["mse_full"] == 0 else f"{m['mse_full']:.5f}")

        st.write("")
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**Image originale**")
                st.image(orig_u8, use_container_width=True, clamp=True)
                if st.button("Effacer la photo", use_container_width=True):
                    st.session_state["uploaded_img"] = None
                    st.session_state["uploaded_name"] = ""
                    st.rerun()
        with c2:
            with st.container(border=True):
                st.markdown("**Image reconstruite**")
                st.image(recon_u8, use_container_width=True, clamp=True)
                png_buf = BytesIO()
                Image.fromarray(recon_u8).save(png_buf, format="PNG")
                st.download_button("Télécharger (PNG)", png_buf.getvalue(), file_name="irm_reconstruite.png", mime="image/png", type="primary", use_container_width=True)
        with c3:
            with st.container(border=True):
                st.markdown(f"**Différence |Orig − Rec|** &nbsp; <span style='color:#5EEAD4;font-family:IBM Plex Mono;font-size:0.78rem;'>max {m['max_diff']}</span>", unsafe_allow_html=True)
                diff_img = np.abs(orig_u8.astype(np.int16) - recon_u8.astype(np.int16)).astype(np.uint8)
                st.image(diff_img * 16, use_container_width=True, clamp=True)
                st.download_button("Flux compressé (.bin)", stream, file_name="irm_compressee.bin", use_container_width=True)

        st.write("")
        with st.container(border=True):
            st.markdown("**Comparaison détaillée : compression & qualité de reconstruction**")
            comp_df = pd.DataFrame([
                {"Indicateur": "Perte de reconstruction (MSE)", "Image entière": f"{m['mse_full']:.6f}", "Zone cerveau (> 0,05)": f"{m['mse_brain']:.6f}"},
                {"Indicateur": "Différence moyenne (MAE) / max", "Image entière": f"{m['mae']:.4f} / {m['max_diff']}", "Zone cerveau (> 0,05)": f"{m['max_diff']} max"},
                {"Indicateur": "PSNR", "Image entière": "∞ (Exact)" if m["psnr_full"] == float("inf") else f"{m['psnr_full']:.2f} dB", "Zone cerveau (> 0,05)": "∞ (Exact)" if m["psnr_brain"] == float("inf") else f"{m['psnr_brain']:.2f} dB"},
                {"Indicateur": "SSIM", "Image entière": f"{m['ssim_full']:.4f}", "Zone cerveau (> 0,05)": f"{m['ssim_brain']:.4f}"},
                {"Indicateur": "Octets économisés / Ratio", "Image entière": f"{saved_bytes} o", "Zone cerveau (> 0,05)": f"{ratio:.2f}:1 ({bpp:.2f} bit/px)"},
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.write("")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            with st.container(border=True):
                st.markdown("**Volume avant / après / économisé**")
                fig, ax = plt.subplots(figsize=(5, 2.7))
                fig.patch.set_alpha(0.0)
                ax.set_facecolor("none")
                ax.bar(["Originale", "Compressée", "Économisés"], [raw_bytes, comp_bytes, saved_bytes], color=["#64748B", "#8B5CF6", "#2DD4BF"], width=0.58)
                ax.tick_params(colors="#A5B4FC", labelsize=8)
                ax.grid(axis="y", color="#C4B5FD", alpha=0.14, linestyle="--")
                for s in ["top", "right", "left"]:
                    ax.spines[s].set_visible(False)
                ax.spines["bottom"].set_color("#334155")
                st.pyplot(fig)
        with g2:
            with st.container(border=True):
                st.markdown("**Distribution des intensités**")
                fig, ax = plt.subplots(figsize=(5, 2.7))
                fig.patch.set_alpha(0.0)
                ax.set_facecolor("none")
                ax.hist(orig_u8.ravel(), bins=28, color="#2DD4BF", alpha=0.92, edgecolor="none")
                ax.tick_params(colors="#A5B4FC", labelsize=8)
                ax.grid(axis="y", color="#C4B5FD", alpha=0.14, linestyle="--")
                for s in ["top", "right", "left"]:
                    ax.spines[s].set_visible(False)
                ax.spines["bottom"].set_color("#334155")
                st.pyplot(fig)

        st.caption(f"Encodage : {enc_ms:.2f} ms · Décodage : {dec_ms:.2f} ms · Pixels cerveau : {m['brain_ratio']*100:.1f} %")

        if st.session_state["history"]:
            with st.container(border=True):
                st.markdown("**Historique des images testées**")
                st.dataframe(pd.DataFrame(st.session_state["history"][:8]), use_container_width=True, hide_index=True)

elif page == "Résultats":
    st.markdown('<div class="eyebrow">Entraînement & performances · Valeurs modifiables</div>', unsafe_allow_html=True)
    st.markdown('<h1 style="margin:0;color:#FFFFFF;font-size:2.4rem;">Résultats du modèle</h1>', unsafe_allow_html=True)
    st.write("Renseignez la perte de reconstruction et le taux de compression de vos essais.")
    st.write("")

    with st.container(border=True):
        st.markdown("**Perte de reconstruction (Loss)**")
        loss_df = st.data_editor(
            pd.DataFrame([
                {"Époque": "Époque 1", "Train Loss": None, "Validation Loss": None},
                {"Époque": "Époque 2", "Train Loss": None, "Validation Loss": None},
                {"Époque": "Époque 3", "Train Loss": None, "Validation Loss": None},
            ]),
            num_rows="dynamic",
            use_container_width=True,
        )
        valid_loss = loss_df.dropna(subset=["Train Loss", "Validation Loss"], how="all")
        if not valid_loss.empty:
            fig, ax = plt.subplots(figsize=(8, 2.9))
            fig.patch.set_alpha(0.0)
            ax.set_facecolor("none")
            if valid_loss["Train Loss"].notna().any():
                ax.plot(valid_loss["Époque"], valid_loss["Train Loss"], marker="o", color="#A78BFA", linewidth=2.2, label="Train Loss")
            if valid_loss["Validation Loss"].notna().any():
                ax.plot(valid_loss["Époque"], valid_loss["Validation Loss"], marker="o", color="#2DD4BF", linewidth=2.2, linestyle="--", label="Validation Loss")
            ax.tick_params(colors="#A5B4FC", labelsize=8)
            ax.grid(axis="y", color="#C4B5FD", alpha=0.14, linestyle="--")
            ax.legend(frameon=False, labelcolor="#E2E8F0")
            for s in ["top", "right", "left"]:
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#334155")
            st.pyplot(fig)

    st.write("")
    with st.container(border=True):
        st.markdown("**Comparaison des taux de compression & fidélité**")
        st.data_editor(
            pd.DataFrame([
                {"Approche": "INN (Lossless)", "Images": "", "Réduction (%)": None, "Rapport": "", "Diff max": ""},
                {"Approche": "ZeroMaskCNN", "Images": "", "Réduction (%)": None, "Rapport": "", "Diff max": ""},
                {"Approche": "UINT32", "Images": "", "Réduction (%)": None, "Rapport": "", "Diff max": ""},
            ]),
            use_container_width=True,
            hide_index=True,
        )

else:
    st.markdown('<div class="eyebrow">Évaluation comparative · Jeu de test</div>', unsafe_allow_html=True)
    st.markdown('<h1 style="margin:0;color:#FFFFFF;font-size:2.4rem;">Évaluation & comparaison</h1>', unsafe_allow_html=True)
    st.write("PSNR / SSIM (image entière et zone cerveau masquée img > 0.05) et comparaison avec ZIP, JPEG et JPEG2000.")
    st.write("")

    with st.container(border=True):
        st.markdown("**Tableau d’évaluation (éditable)**")
        eval_df = st.data_editor(
            pd.DataFrame([
                {"Méthode": "INN + ZeroMask", "Réduction (%)": None, "PSNR entier (dB)": None, "PSNR cerveau (dB)": None, "SSIM entier": None, "SSIM cerveau": None, "Diff max": ""},
                {"Méthode": "ZIP", "Réduction (%)": None, "PSNR entier (dB)": None, "PSNR cerveau (dB)": None, "SSIM entier": None, "SSIM cerveau": None, "Diff max": ""},
                {"Méthode": "JPEG", "Réduction (%)": None, "PSNR entier (dB)": None, "PSNR cerveau (dB)": None, "SSIM entier": None, "SSIM cerveau": None, "Diff max": ""},
                {"Méthode": "JPEG2000", "Réduction (%)": None, "PSNR entier (dB)": None, "PSNR cerveau (dB)": None, "SSIM entier": None, "SSIM cerveau": None, "Diff max": ""},
            ]),
            use_container_width=True,
            hide_index=True,
        )

    st.write("")
    with st.container(border=True):
        metric = st.selectbox("Graphique à afficher", ["Réduction (%)", "PSNR cerveau (dB)", "PSNR entier (dB)", "SSIM cerveau"])
        plot_df = eval_df[["Méthode", metric]].dropna()
        if not plot_df.empty:
            fig, ax = plt.subplots(figsize=(7.5, 2.9))
            fig.patch.set_alpha(0.0)
            ax.set_facecolor("none")
            ax.bar(plot_df["Méthode"], plot_df[metric], color=["#8B5CF6", "#2DD4BF", "#F59E0B", "#60A5FA"][:len(plot_df)], width=0.55)
            ax.tick_params(colors="#A5B4FC", labelsize=8)
            ax.grid(axis="y", color="#C4B5FD", alpha=0.14, linestyle="--")
            for s in ["top", "right", "left"]:
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#334155")
            st.pyplot(fig)
        else:
            st.info(f"Renseignez la colonne « {metric} » pour tracer le graphique.")
`;

export const STREAMLIT_REQUIREMENTS = `streamlit>=1.38.0
numpy>=1.26.0
pandas>=2.2.0
pillow>=10.0.0
matplotlib>=3.8.0
# Décommentez pour charger vos poids PyTorch (.pth) :
# torch>=2.2.0
`;

export const STREAMLIT_CONFIG_TOML = `[theme]
base="dark"
primaryColor="#8B5CF6"
backgroundColor="#070818"
secondaryBackgroundColor="#0B0D1D"
textColor="#F1F5F9"
font="sans serif"
`;
