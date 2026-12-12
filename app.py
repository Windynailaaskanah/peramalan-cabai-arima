"""Peramalan harga cabai merah dengan ARIMA(p, d, q), dihitung manual (tanpa statsmodels).

Urutan dan rumus sama dengan workbook Excel:
1) differencing + uji Dickey-Fuller  2) ACF/PACF  3) estimasi (conditional least squares)
4) diagnostik Ljung-Box  5) evaluasi MAE/RMSE/MAPE  6) peramalan + selang 95% (bobot psi).

Struktur file:
  A. Tampilan  : konstanta warna, CSS, helper card/judul/grafik   (bagian ini yang boleh diubah-ubah)
  B. Logika    : load_df ... model_name                           (perhitungan ARIMA, JANGAN diubah)
  C. Halaman   : sidebar, kartu ringkasan, 6 tab                  (hanya menata tampilan hasil B)
"""
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2

st.set_page_config(page_title="ARIMA Cabai Merah", page_icon="🌶️", layout="wide")

# ================================================================= A. TAMPILAN
DATA_PATH = Path(__file__).parent / "data" / "cabai_merah_jatim.xlsx"
DF_CRIT = -2.86

# Palet: rose / pink lembut dengan aksen soft red. Ubah di sini untuk mengganti warna grafik.
C_ACC = "#E11D48"    # aksen utama: ramalan, PACF, highlight
C_ACC_D = "#BE123C"  # aksen gelap: tab aktif, angka sorotan
C_DATA = "#374151"   # data aktual / ACF (abu gelap)
C_TEST = "#D97706"   # tebakan 1 hari pada data uji
C_GRID = "#9CA3AF"   # garis batas / bantu
C_BAND = "rgba(225,29,72,0.14)"  # selang kepercayaan 95%
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');
:root{--bg:#FFF7F8;--card:#FFFFFF;--line:#FECDD3;--line2:#FBCFE8;--ink:#1F2937;--ink2:#374151;--mute:#6B7280;
      --acc:#E11D48;--acc-d:#BE123C;--acc-dd:#881337;--blush:#FFF1F2;--blush2:#FFE4E6;--rose:#FDF2F8;--rose2:#FCE7F3;
      --coral:#FEF2F2;--coral2:#FEE2E2}
html,body,.stApp,[class*="css"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink)}
.stApp{background:linear-gradient(180deg,#FFF5F6 0%,#FFF9FA 40%,#FFF7F8 100%)}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1240px}

/* --- judul halaman --- */
.hero{background:linear-gradient(135deg,#FFE4E6 0%,#FFF1F2 45%,#FFFFFF 100%);border:1px solid var(--line);border-radius:14px;
      padding:20px 24px;margin-bottom:18px;box-shadow:0 1px 2px rgba(190,18,60,.05),0 8px 22px rgba(190,18,60,.07)}
.hero .tag{display:inline-block;font-size:.78rem;font-weight:600;color:var(--acc-dd);background:#fff;
      border:1px solid var(--line);border-radius:999px;padding:3px 10px;margin-bottom:8px}
.hero h1{font-family:'Space Grotesk','Inter',sans-serif;font-size:1.9rem;font-weight:700;margin:0;padding:.15rem 0 0;color:var(--ink);line-height:1.2}
.hero p{margin:6px 0 0;color:var(--mute);font-size:.95rem}
.step-title{font-family:'Space Grotesk','Inter',sans-serif;font-size:1.3rem;font-weight:700;color:var(--acc-dd);margin:.4rem 0 .2rem}
.ctitle{font-weight:600;font-size:.98rem;color:var(--ink);margin-bottom:2px}
.csub{font-size:.82rem;color:var(--mute);margin-bottom:8px}
.side-brand{font-family:'Space Grotesk','Inter',sans-serif;font-size:1.15rem;font-weight:700;color:var(--acc-dd);margin:0 0 4px}

/* --- card konten: putih dengan semburat pink, border rose --- */
div[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(180deg,#FFFFFF 0%,#FFF9FA 100%);
      border:1px solid var(--line)!important;border-radius:12px!important;
      box-shadow:0 1px 2px rgba(190,18,60,.04),0 4px 14px rgba(190,18,60,.06);padding:.9rem 1.05rem}
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlockBorderWrapper"]{box-shadow:none}
div[data-testid="stVerticalBlock"]{gap:.9rem}

/* --- card metrik: variasi warna lembut + garis aksen di atas --- */
div[data-testid="stVerticalBlockBorderWrapper"]:has([class*="st-key-card_t1"]),[class*="st-key-card_t1"]{
      background:linear-gradient(135deg,#FFF1F2,#FFE4E6)!important;border:1px solid var(--line)!important;border-top:3px solid var(--acc)!important}
div[data-testid="stVerticalBlockBorderWrapper"]:has([class*="st-key-card_t2"]),[class*="st-key-card_t2"]{
      background:linear-gradient(135deg,#FDF2F8,#FCE7F3)!important;border:1px solid var(--line2)!important;border-top:3px solid #DB2777!important}
div[data-testid="stVerticalBlockBorderWrapper"]:has([class*="st-key-card_t3"]),[class*="st-key-card_t3"]{
      background:linear-gradient(135deg,#FEF2F2,#FEE2E2)!important;border:1px solid #FECACA!important;border-top:3px solid var(--acc-d)!important}
div[data-testid="stVerticalBlockBorderWrapper"]:has([class*="st-key-card_hl"]),[class*="st-key-card_hl"]{
      background:linear-gradient(135deg,#FFE4E6,#FECDD3)!important;border:1px solid #FDA4AF!important;border-top:3px solid var(--acc-d)!important}

/* --- angka metrik --- */
[data-testid="stMetric"]{min-height:100px}
[data-testid="stMetricLabel"]{color:var(--mute);font-size:.8rem;font-weight:500}
[data-testid="stMetricValue"]{font-size:1.6rem;font-weight:700;color:var(--ink)}
[data-testid="stMetricValue"] div{white-space:normal;overflow:visible;text-overflow:clip}
[class*="st-key-card_hl"] [data-testid="stMetricValue"]{color:var(--acc-dd)}

/* --- tab --- */
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.stTabs [data-baseweb="tab"]{height:auto;padding:.55rem .95rem;border-radius:10px 10px 0 0;color:var(--mute);font-weight:500}
.stTabs [aria-selected="true"]{color:var(--acc-d)!important;font-weight:600;background:#FFF1F2}
.stTabs [data-baseweb="tab-highlight"]{background:var(--acc);height:3px}
.stTabs [data-baseweb="tab-panel"]{padding-top:1rem}

/* --- expander (Penjelasan singkat) --- */
[data-testid="stExpander"]{background:linear-gradient(180deg,#FFF8F9,#FFF1F2);border:1px solid var(--line)!important;border-radius:12px!important;
      box-shadow:0 1px 2px rgba(190,18,60,.04)}
[data-testid="stExpander"] summary{font-weight:600;color:var(--acc-dd)}

/* --- kotak pesan, tombol, input --- */
[data-testid="stAlert"]{border-radius:10px}
.stDownloadButton button{border-radius:8px;border:1px solid var(--line);font-weight:600;color:var(--acc-dd);background:#FFF1F2}
.stDownloadButton button:hover{border-color:var(--acc);color:var(--acc-d);background:#FFE4E6}
[data-testid="stDataFrame"]{border-radius:8px;overflow:hidden}

/* --- sidebar --- */
section[data-testid="stSidebar"]{background:#FFF1F2;border-right:1px solid var(--line)}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(180deg,#FFFFFF,#FFF5F6);
      box-shadow:none;padding:.7rem .85rem;border:1px solid var(--line)!important}
section[data-testid="stSidebar"] .stSlider{padding-bottom:.2rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

_card_n = [0]


def card(hl=False, tone=None):
    """Kotak berbingkai. tone=1/2/3 memberi warna lembut (blush/rose/coral) + garis aksen atas;
    hl=True = kartu sorotan (angka metrik berwarna merah tua)."""
    _card_n[0] += 1
    k = "card" + ("_hl" if hl else "") + (f"_t{tone}" if tone else "") + f"_{_card_n[0]}"
    return st.container(border=True, key=k)


def head(text):
    st.markdown(f'<div class="step-title">{text}</div>', unsafe_allow_html=True)


def ctitle(text, sub=None):
    html = f'<div class="ctitle">{text}</div>'
    if sub:
        html += f'<div class="csub">{sub}</div>'
    st.markdown(html, unsafe_allow_html=True)


def polish(fig):
    """Samakan gaya semua grafik Plotly dengan tema card (hanya warna/font/grid)."""
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                      font=dict(family=FONT, color=C_DATA, size=12), hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(gridcolor="#EEF2F7", linecolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF2F7", linecolor="#E2E8F0", zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(polish(fig), width="stretch", theme=None)


# ================================================================= B. LOGIKA (jangan diubah)
# ----------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_df(file) -> pd.DataFrame:
    name = getattr(file, "name", str(file)).lower()
    df = pd.read_csv(file) if name.endswith(".csv") else pd.read_excel(file)
    cols = {c.lower(): c for c in df.columns}
    dcol = next((cols[c] for c in cols if "tanggal" in c or "date" in c), None)
    pcol = next((cols[c] for c in cols if "harga" in c or "price" in c), None)
    if dcol is None or pcol is None:
        raise ValueError("File harus punya kolom tanggal (mis. 'Tanggal') dan harga (mis. 'Harga_Rp_per_kg').")
    out = df[[dcol, pcol]].copy()
    out.columns = ["Tanggal", "Harga"]
    out["Tanggal"] = pd.to_datetime(out["Tanggal"])
    out = out.dropna().sort_values("Tanggal").drop_duplicates("Tanggal").set_index("Tanggal")
    full = out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D"))
    n_gap = int(full["Harga"].isna().sum())
    full["Harga"] = full["Harga"].interpolate()
    full.index.name = "Tanggal"
    full.attrs["n_gap"] = n_gap
    return full


# ================================================================= ARIMA(p,d,q)
def difference(y, d):
    z = np.asarray(y, float)
    for _ in range(d):
        z = np.diff(z)
    return z


def residuals(par, z, p, q):
    """e_t = z_t - c - sum(phi_i z_{t-i}) - sum(theta_j e_{t-j}); e awal = 0 (CLS)."""
    c, phi, theta = par[0], par[1:1 + p], par[1 + p:1 + p + q]
    s = max(p, q)
    u = z[s:] - c
    for i in range(p):
        u = u - phi[i] * z[s - 1 - i: len(z) - 1 - i]
    return lfilter([1.0], np.r_[1.0, theta], u) if q else u


@st.cache_data(show_spinner=False)
def fit_arima(y_fit, p, d, q):
    z = difference(y_fit, d)
    k = 1 + p + q

    def sse(par):
        return float(np.sum(residuals(par, z, p, q) ** 2))

    starts = [np.r_[z.mean(), np.full(p + q, 0.1)], np.r_[z.mean(), np.full(p + q, 0.5)]]
    if d == 0 and p:
        starts.append(np.r_[z.mean() * 0.05, np.r_[np.full(p, 0.9 / p), np.full(q, 0.1)]])
    best = None
    for x0 in starts:
        r = minimize(sse, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-6, "maxiter": 20000})
        r = minimize(sse, r.x, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-8, "maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r
    par = best.x
    e = residuals(par, z, p, q)
    n = len(e)
    s2 = float(np.sum(e ** 2) / n)
    return dict(p=p, d=d, q=q, c=float(par[0]), phi=par[1:1 + p], theta=par[1 + p:], e=e, sse=float(np.sum(e ** 2)),
                n=n, sigma2=s2, aic=n * np.log(s2) + 2 * k, bic=n * np.log(s2) + k * np.log(n), k=k)


def filter_series(m, y):
    """Residual berantai untuk seluruh y memakai parameter m. Return e, zhat, indeks y, yhat."""
    p, d, q = m["p"], m["d"], m["q"]
    z = difference(y, d)
    s = max(p, q)
    par = np.r_[m["c"], m["phi"], m["theta"]]
    e = residuals(par, z, p, q)
    zhat = z[s:] - e
    yi = d + s + np.arange(len(e))
    yhat = np.asarray(y)[yi] - e  # y_t - e_t, kesalahan level = kesalahan residual
    return e, zhat, yi, yhat


def forecast(m, y, h):
    p, d, q = m["p"], m["d"], m["q"]
    y = np.asarray(y, float)
    z = difference(y, d)
    e_hist, _, _, _ = filter_series(m, y)
    zh = list(z[-p:]) if p else []
    eh = list(e_hist[-q:]) if q else []
    psi = [1.0]
    for j in range(1, h):
        v = m["theta"][j - 1] if j <= q else 0.0
        for i in range(1, p + 1):
            if j - i >= 0:
                v += m["phi"][i - 1] * psi[j - i]
        psi.append(v)
    Psi = np.array(psi)
    for _ in range(d):
        Psi = np.cumsum(Psi)
    cum = np.cumsum(Psi ** 2)
    lvl, dl = y[-1], (y[-1] - y[-2] if d == 2 else 0.0)
    rows = []
    for k in range(1, h + 1):
        zf = m["c"] + sum(m["phi"][i] * zh[-1 - i] for i in range(p)) + sum(m["theta"][j] * eh[-1 - j] for j in range(q))
        zh.append(zf)
        eh.append(0.0)
        if d == 0:
            lvl = zf
        elif d == 1:
            lvl += zf
        else:
            dl += zf
            lvl += dl
        se = np.sqrt(m["sigma2"] * cum[k - 1])
        rows.append((k, zf, psi[k - 1], Psi[k - 1], cum[k - 1], se, lvl, lvl - 1.96 * se, lvl + 1.96 * se))
    return pd.DataFrame(rows, columns=["h", "zf", "psi", "Psi", "cumPsi2", "SE", "Ramalan", "Bawah", "Atas"])


def acf_mean(x, nlags):
    x = np.asarray(x) - np.mean(x)
    den = np.sum(x ** 2)
    return np.array([np.sum(x[k:] * x[:len(x) - k]) / den for k in range(1, nlags + 1)])


def acf_raw(e, nlags):
    den = np.sum(e ** 2)
    return np.array([np.sum(e[k:] * e[:len(e) - k]) / den for k in range(1, nlags + 1)])


def pacf_dl(r):
    out, prev, tab = [], [], []
    for k in range(1, len(r) + 1):
        num = r[k - 1] - sum(prev[j] * r[k - 2 - j] for j in range(k - 1))
        den = 1 - sum(prev[j] * r[j] for j in range(k - 1))
        pk = num / den
        prev = [prev[j] - pk * prev[k - 2 - j] for j in range(k - 1)] + [pk]
        out.append(pk)
        tab.append(prev)
    return np.array(out)


def df_test(z):
    """dz_t = a + g*z_{t-1}; return g, SE, t-hitung."""
    dz, zl = np.diff(z), z[:-1]
    X = np.c_[np.ones_like(zl), zl]
    beta, *_ = np.linalg.lstsq(X, dz, rcond=None)
    res = dz - X @ beta
    s2 = res @ res / (len(dz) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return beta[1], se, beta[1] / se


def ljung_box_table(e, lags, npar):
    r = acf_raw(e, lags)
    n = len(e)
    qk = n * (n + 2) * np.cumsum(r ** 2 / (n - np.arange(1, lags + 1)))
    pv = [chi2.sf(qk[i], (i + 1) - npar) if (i + 1) > npar else np.nan for i in range(lags)]
    return pd.DataFrame({"Lag": np.arange(1, lags + 1), "ACF residual": r, "Q kumulatif": qk, "p-value": pv})


@st.cache_data(show_spinner=False)
def evaluate(y, NT, fit_len, p, d, q):
    m = fit_arima(y[:fit_len], p, d, q)
    e, zhat, yi, yhat = filter_series(m, y)
    mask = yi >= NT
    err = (y[yi] - yhat)[mask]
    act = y[yi][mask]
    lb = ljung_box_table(m["e"], 10, p + q)
    return dict(m=m, e=e, zhat=zhat, yi=yi, yhat=yhat, mask=mask, mae=float(np.mean(np.abs(err))),
                rmse=float(np.sqrt(np.mean(err ** 2))), mape=float(np.mean(np.abs(err) / act) * 100),
                lbp=float(lb["p-value"].iloc[-1]) if 10 > p + q else np.nan)


def rp(v, d=0):
    return f"Rp{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def idn(v, d=0):
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def model_name(p, d, q):
    return f"ARIMA({p},{d},{q})"


# ================================================================= C. HALAMAN
st.markdown(
    '<div class="hero"><span class="tag">ARIMA(p, d, q)</span>'
    '<h1>🌶️ Peramalan Harga Cabai Merah dengan ARIMA</h1>'
    '<p>Metode dan rumus sama dengan workbook Excel: ARIMA(p, d, q) = AR (p) + Integrated/selisih (d) + MA (q).</p></div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-brand">Pengaturan</div>', unsafe_allow_html=True)
    with card():
        ctitle("Data")
        up = st.file_uploader("Unggah data (xlsx/csv)", type=["xlsx", "csv"],
                              help="Kolom wajib: tanggal dan harga. Kosong = pakai data cabai merah Jawa Timur bawaan.")
    with card():
        ctitle("Orde model ARIMA(p, d, q)")
        c1, c2, c3 = st.columns(3)
        p = c1.selectbox("p (AR)", [0, 1, 2], index=1, help="Berapa nilai masa lalu yang dipakai langsung.")
        d = c2.selectbox("d (I)", [0, 1, 2], index=1, help="Berapa kali data di-selisih-kan agar stasioner.")
        q = c3.selectbox("q (MA)", [0, 1, 2], index=1, help="Berapa kesalahan tebakan masa lalu yang dipakai.")
    with card():
        ctitle("Peramalan dan evaluasi")
        horizon = st.slider("Ramalan ke depan (hari)", 1, 30, 7)
        n_test = st.slider("Hari terakhir untuk data uji", 10, 60, 30)
        refit = st.checkbox("Estimasi ulang dengan seluruh data", value=False,
                            help="Matikan agar parameter hanya dari data latih (sama dengan Excel).")
    st.caption("Default = ARIMA(1,1,1), 7 hari, data uji 30 hari, sama dengan workbook.")

try:
    df = load_df(up) if up is not None else load_df(DATA_PATH)
except Exception as ex:  # noqa: BLE001
    st.error(f"Data tidak bisa dibaca: {ex}")
    st.stop()

y = df["Harga"].to_numpy(float)
dates = df.index
N = len(y)
if N < n_test + 60:
    st.error("Data terlalu pendek. Butuh minimal sekitar 90 hari.")
    st.stop()
NT = N - n_test
FIT = N if refit else NT
if df.attrs.get("n_gap"):
    st.info(f"{df.attrs['n_gap']} hari kosong diisi interpolasi linear.")

res = evaluate(y, NT, FIT, p, d, q)
m = res["m"]
fc = forecast(m, y, horizon)
fc["Tanggal"] = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon)
name = model_name(p, d, q)

# ----------------------------------------------------------------- kartu ringkasan
top = st.columns(5, gap="medium")
with top[0], card(tone=1):
    st.metric("Model", name)
with top[1], card(tone=2):
    st.metric("AIC", idn(m["aic"], 1))
with top[2], card(tone=3):
    st.metric("MAPE data uji", f"{idn(res['mape'], 2)}%")
with top[3], card(hl=True):
    st.metric(f"Ramalan hari ke-{horizon}", rp(fc["Ramalan"].iloc[-1]),
              f"{fc['Ramalan'].iloc[-1] - y[-1]:+,.0f}".replace(",", "."), delta_color="off")
with top[4], card(tone=1):
    st.metric("Selang 95%", f"±{rp(1.96 * fc['SE'].iloc[-1])}")

tabs = st.tabs(["1 · Stasioneritas (d)", "2 · ACF & PACF (p, q)", "3 · Estimasi", "4 · Diagnostik",
                "5 · Evaluasi & perbandingan", "6 · Peramalan"])

# ----------------------------------------------------------------- 1
with tabs[0]:
    head("Langkah 1. Uji stasioneritas dan differencing (menentukan d)")
    with st.expander("Penjelasan singkat", expanded=False):
        st.markdown(
            "Deret **stasioner** artinya rata-rata dan naik-turunnya stabil. ARIMA butuh data seperti itu, "
            "jadi data harga diubah menjadi **selisih**: Δy = harga hari ini − harga kemarin.\n\n"
            "Uji Dickey-Fuller meregresikan perubahan terhadap nilai kemarin: ΔZₜ = a + γ·Zₜ₋₁ + εₜ. "
            "Jika t-hitung = γ / SE lebih kecil dari nilai kritis −2,86 (α = 5%), data stasioner.")
        st.latex(r"\Delta y_t = y_t - y_{t-1}")
    rows = []
    for dd in (0, 1, 2):
        zz = difference(y[:NT], dd)
        g, se, t = df_test(zz)
        rows.append({"Deret": ["Level (d=0)", "Selisih 1 (d=1)", "Selisih 2 (d=2)"][dd], "γ": g, "Std. error": se, "t-hitung": t,
                     "Nilai kritis 5%": DF_CRIT, "Kesimpulan": "Stasioner" if t < DF_CRIT else "Tidak stasioner"})
    dft = pd.DataFrame(rows)
    with card():
        ctitle("Hasil uji Dickey-Fuller", "Dihitung pada data latih. t-hitung lebih kecil dari −2,86 berarti stasioner.")
        st.dataframe(dft.style.format({"γ": "{:.5f}", "Std. error": "{:.5f}", "t-hitung": "{:.3f}", "Nilai kritis 5%": "{:.2f}"}),
                     hide_index=True, width="stretch")
        sug = next((i for i, r in dft.iterrows() if r["t-hitung"] < DF_CRIT), 2)
        msg = f"d paling kecil yang membuat data stasioner: **d = {sug}**. Saat ini memakai d = {d}."
        if sug == d:
            st.success(msg)
        else:
            st.warning(msg)
    z_all = difference(y, d)
    c1, c2 = st.columns(2, gap="medium")
    with c1, card():
        ctitle("Harga asli (Rp/kg)", "Naik-turun jauh, rata-ratanya tidak tetap.")
        f1 = go.Figure(go.Scatter(x=dates, y=y, line=dict(color=C_DATA, width=1.6)))
        f1.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        show(f1)
    with c2, card():
        ctitle(f"Setelah differencing d = {d}", "Bolak-balik di sekitar nol berarti stasioner.")
        f2 = go.Figure(go.Scatter(x=dates[d:], y=z_all, line=dict(color=C_ACC, width=1.2)))
        f2.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
        show(f2)
    with st.expander("Data (tabel)"):
        tb = pd.DataFrame({"t": np.arange(1, N + 1), "Tanggal": dates.strftime("%Y-%m-%d"), "Harga y": y,
                           "Set": np.where(np.arange(1, N + 1) <= NT, "Train", "Test")})
        tb["Δ^d y"] = np.r_[np.full(d, np.nan), z_all]
        st.dataframe(tb, hide_index=True, width="stretch", height=300)

# ----------------------------------------------------------------- 2
with tabs[1]:
    head("Langkah 2. ACF dan PACF (menentukan p dan q)")
    with st.expander("Penjelasan singkat"):
        st.markdown(
            "**ACF**: keterkaitan nilai hari ini dengan k hari lalu (termasuk pengaruh titipan lewat hari di antaranya). "
            "**PACF**: keterkaitan langsung, pengaruh titipan dibuang. Batang di luar batas ±1,96/√n dianggap nyata.\n\n"
            "- PACF terputus di lag p, ACF turun perlahan → AR(p)\n- ACF terputus di lag q, PACF turun perlahan → MA(q)\n"
            "- Keduanya muncul di lag 1 → bisa AR(1), MA(1), atau campuran.")
    zt = difference(y[:NT], d)
    LAG = 12
    r_lvl = acf_mean(y[:NT], LAG)
    r_d = acf_mean(zt, LAG)
    pr = pacf_dl(r_d)
    bound = 1.96 / np.sqrt(len(zt))
    lags = list(range(1, LAG + 1))
    with card():
        ctitle("ACF dan PACF", "Batang yang melewati garis putus-putus dianggap hubungan nyata.")
        fig = go.Figure()
        fig.add_bar(x=lags, y=r_d, name=f"ACF (d={d})", marker_color=C_DATA)
        fig.add_bar(x=lags, y=pr, name=f"PACF (d={d})", marker_color=C_ACC)
        for sgn in (1, -1):
            fig.add_hline(y=sgn * bound, line_dash="dash", line_color=C_GRID)
        fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Lag", legend=dict(orientation="h", y=1.1))
        show(fig)
        st.caption(f"Batas signifikansi ±{bound:.4f} (n = {len(zt)}). ACF level yang turun sangat lambat menandakan data belum stasioner.")
    tab_acf = pd.DataFrame({"Lag k": lags, "ACF level y": r_lvl, f"ACF d={d}": r_d, f"PACF d={d}": pr,
                            "Batas +": bound, "Batas −": -bound,
                            "Signif. ACF": np.where(np.abs(r_d) > bound, "Ya", "Tidak"),
                            "Signif. PACF": np.where(np.abs(pr) > bound, "Ya", "Tidak")})
    with card():
        ctitle("Tabel ACF dan PACF")
        st.dataframe(tab_acf.style.format({c: "{:.3f}" for c in tab_acf.columns if c not in ("Lag k", "Signif. ACF", "Signif. PACF")}),
                     hide_index=True, width="stretch")

# ----------------------------------------------------------------- 3
with tabs[2]:
    head(f"Langkah 3. Estimasi parameter {name}")
    with st.expander("Penjelasan singkat"):
        st.markdown(
            "Parameter dicari agar **SSE** (jumlah kuadrat kesalahan) paling kecil (*conditional least squares*). "
            "Residual dihitung berantai (rekursif) dengan nilai awal e = 0. Di Excel ini dilakukan Solver, di sini dengan "
            "optimasi Nelder-Mead pada kriteria yang sama.")
    zsym = f"\\Delta^{d} y" if d > 1 else ("\\Delta y" if d == 1 else "y")
    eq = f"{zsym}_t = c" + "".join(f" + \\phi_{i + 1}{zsym}_{{t-{i + 1}}}" for i in range(p)) + \
        "".join(f" + \\theta_{j + 1}e_{{t-{j + 1}}}" for j in range(q)) + " + e_t"
    with card():
        ctitle("Persamaan model")
        st.latex(eq)
    a, b = st.columns([1, 1], gap="medium")
    prm = [("c (konstanta)", m["c"])] + [(f"φ{i + 1} (AR)", v) for i, v in enumerate(m["phi"])] + [(f"θ{j + 1} (MA)", v) for j, v in enumerate(m["theta"])]
    chk = []
    if p:
        chk.append(("Stasioner? |φ|<1", "OK" if np.all(np.abs(m["phi"]) < 1) else "TIDAK"))
    if q:
        chk.append(("Invertibel? |θ|<1", "OK" if np.all(np.abs(m["theta"]) < 1) else "TIDAK"))
    with a, card():
        ctitle("Parameter")
        prm_s = [(k_, f"{v_:.4f}") for k_, v_ in prm] + chk
        st.dataframe(pd.DataFrame(prm_s, columns=["Parameter", "Nilai"]), hide_index=True, width="stretch")
    with b, card():
        ctitle("Ukuran kecocokan (data latih)")
        st.dataframe(pd.DataFrame({"Ukuran": ["n efektif", "SSE", "σ² = SSE/n", "Jumlah parameter k", "AIC = n·ln(SSE/n)+2k", "BIC = n·ln(SSE/n)+k·ln(n)"],
                                   "Nilai": [str(m["n"]), idn(m["sse"]), idn(m["sigma2"]), str(m["k"]), idn(m["aic"], 2), idn(m["bic"], 2)]}),
                     hide_index=True, width="stretch")

    # tabel residual seperti sheet model di Excel
    s_ = max(p, q)
    e_all, zhat_all, yi, yhat = res["e"], res["zhat"], res["yi"], res["yhat"]
    z_full = np.r_[np.full(d, np.nan), difference(y, d)]
    T = pd.DataFrame({"t": np.arange(1, N + 1), "Tanggal": dates.strftime("%Y-%m-%d"), "Harga aktual y": y, "Δ^d y aktual": z_full})
    T["Δŷ model"] = np.nan
    T["Residual e"] = np.nan
    T["ŷ level"] = np.nan
    T.loc[yi, "Δŷ model"] = zhat_all
    T.loc[yi, "Residual e"] = e_all
    T.loc[yi, "ŷ level"] = yhat
    T["Set"] = np.where(np.arange(1, N + 1) <= NT, "Train", "Test")
    T["Error y−ŷ (test)"] = np.where(T["Set"] == "Test", T["Harga aktual y"] - T["ŷ level"], np.nan)
    T["|Error|/y (test)"] = np.abs(T["Error y−ŷ (test)"]) / T["Harga aktual y"]
    with card():
        ctitle("Tabel perhitungan residual", "Sama dengan sheet ARIMA di Excel.")
        st.dataframe(T.style.format({"Harga aktual y": "{:,.0f}", "Δ^d y aktual": "{:,.0f}", "Δŷ model": "{:,.1f}", "Residual e": "{:,.1f}",
                                     "ŷ level": "{:,.0f}", "Error y−ŷ (test)": "{:,.0f}", "|Error|/y (test)": "{:.2%}"}, na_rep=""),
                     hide_index=True, width="stretch", height=320)
        buf = BytesIO()
        T.to_excel(buf, index=False, sheet_name=name)
        st.download_button("Unduh tabel residual (Excel)", buf.getvalue(), f"residual_{name}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with card():
        ctitle("Hitung satu hari", "Geser untuk melihat substitusi angka pada persamaan.")
        ok_idx = np.arange(d + s_, min(NT, FIT))
        pick = st.slider("Hari", int(ok_idx[0]) + 1, int(ok_idx[-1]) + 1, int(ok_idx[min(60, len(ok_idx) - 1)]) + 1,
                         format="%d", help="Nomor hari t (1 = hari pertama).")
        ti = pick - 1
        j = ti - d
        zf = np.r_[np.zeros(0), difference(y, d)]
        ef = np.r_[np.zeros(s_), e_all]
        terms = [f"{m['c']:.4f}"]
        sub_vals = [m["c"]]
        for i in range(p):
            terms.append(f"{m['phi'][i]:.4f} × ({zf[j - 1 - i]:,.0f})")
            sub_vals.append(m["phi"][i] * zf[j - 1 - i])
        for k_ in range(q):
            terms.append(f"{m['theta'][k_]:.4f} × ({ef[j - 1 - k_]:,.1f})")
            sub_vals.append(m["theta"][k_] * ef[j - 1 - k_])
        zh = sum(sub_vals)
        st.markdown(f"Tanggal **{dates[ti].strftime('%d %b %Y')}**: tebakan Δŷ = " + " + ".join(terms) + f" = **{zh:,.1f}**  \n"
                    f"Nilai sebenarnya = {zf[j]:,.0f}, jadi kesalahan e = {zf[j]:,.0f} − ({zh:,.1f}) = **{zf[j] - zh:,.1f}**")

# ----------------------------------------------------------------- 4
with tabs[3]:
    head("Langkah 4. Diagnostik residual (Ljung-Box)")
    with st.expander("Penjelasan singkat"):
        st.markdown("Jika model sudah menangkap semua pola, residualnya acak (**white noise**). "
                    "Uji Ljung-Box memeriksa itu. **p-value > 0,05** berarti residual acak (bagus). df = lag − p − q.")
        st.latex(r"Q = n(n+2)\sum_{k=1}^{m}\frac{r_k^2}{n-k}")
    lb = ljung_box_table(m["e"], 10, p + q)
    cA, cB = st.columns([1, 1], gap="medium")
    with cA, card():
        ctitle("Tabel Ljung-Box", "Q kumulatif dan p-value per lag.")
        st.dataframe(lb.style.format({"ACF residual": "{:.3f}", "Q kumulatif": "{:.2f}", "p-value": "{:.3f}"}, na_rep=""), hide_index=True, width="stretch")
    with cB, card():
        ctitle("ACF residual", "Batang sebaiknya berada di dalam garis putus-putus.")
        fig = go.Figure(go.Bar(x=lb["Lag"], y=lb["ACF residual"], marker_color=C_DATA))
        b3 = 1.96 / np.sqrt(len(m["e"]))
        for sgn in (1, -1):
            fig.add_hline(y=sgn * b3, line_dash="dash", line_color=C_GRID)
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Lag", yaxis_title="ACF residual")
        show(fig)
    pv = res["lbp"]
    if np.isnan(pv):
        st.info("Lag 10 tidak lebih besar dari p + q, uji tidak dapat dihitung.")
    elif pv > 0.05:
        st.success(f"p-value lag 10 = {pv:.3f} > 0,05. Residual white noise, model memadai.")
    else:
        st.warning(f"p-value lag 10 = {pv:.3f} ≤ 0,05. Residual masih berpola, coba orde lain.")

# ----------------------------------------------------------------- 5
with tabs[4]:
    head("Langkah 5. Evaluasi pada data uji dan perbandingan model")
    with st.expander("Penjelasan singkat"):
        st.markdown(f"Parameter dikunci dari data latih, lalu model meramal 1 hari ke depan untuk tiap hari di {n_test} hari terakhir. "
                    "Kesalahannya dirata-ratakan. **AIC/BIC** menilai kecocokan sambil menghukum model yang terlalu rumit (makin kecil makin baik).")
        st.latex(r"MAE=\frac1n\sum|y-\hat y|\quad RMSE=\sqrt{\frac1n\sum(y-\hat y)^2}\quad MAPE=\frac1n\sum\frac{|y-\hat y|}{y}")
    e1, e2, e3, e4 = st.columns(4, gap="medium")
    with e1, card(tone=1):
        st.metric("MAE (Rp/kg)", idn(res["mae"]))
    with e2, card(tone=2):
        st.metric("RMSE (Rp/kg)", idn(res["rmse"]))
    with e3, card(hl=True):
        st.metric("MAPE", f"{idn(res['mape'], 2)}%")
    with e4, card(tone=3):
        st.metric("n uji", str(int(res["mask"].sum())))
    ti_ = res["yi"][res["mask"]]
    with card():
        ctitle("Aktual vs tebakan 1 hari pada data uji")
        fg = go.Figure()
        fg.add_scatter(x=dates[ti_], y=y[ti_], name="Aktual", line=dict(color=C_DATA, width=2))
        fg.add_scatter(x=dates[ti_], y=res["yhat"][res["mask"]], name="Tebakan 1 hari", line=dict(color=C_TEST, width=2, dash="dot"))
        fg.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Rp/kg", legend=dict(orientation="h", y=1.1))
        show(fg)

    cand = [(1, d, 0), (0, d, 1), (1, d, 1)]
    if (p, d, q) not in cand:
        cand.append((p, d, q))
    rows = []
    for pp, dd, qq in cand:
        r_ = evaluate(y, NT, FIT, pp, dd, qq)
        mm = r_["m"]
        rows.append({"Model": model_name(pp, dd, qq), "k": mm["k"], "SSE train": mm["sse"], "AIC": mm["aic"], "BIC": mm["bic"],
                     "MAE test": r_["mae"], "RMSE test": r_["rmse"], "MAPE test (%)": r_["mape"],
                     "Ljung-Box p (lag 10)": r_["lbp"], "Resid. white noise?": "Ya" if r_["lbp"] > 0.05 else "Tidak"})
    cmp_df = pd.DataFrame(rows)
    with card():
        ctitle("Perbandingan model", "Orde d mengikuti sidebar. Sel hijau = AIC terkecil.")
        st.dataframe(cmp_df.style.format({"SSE train": "{:,.0f}", "AIC": "{:,.2f}", "BIC": "{:,.2f}", "MAE test": "{:,.0f}", "RMSE test": "{:,.0f}",
                                          "MAPE test (%)": "{:.2f}", "Ljung-Box p (lag 10)": "{:.3f}"}).highlight_min(subset=["AIC"], color="#CDEAD9"),
                     hide_index=True, width="stretch")
        bi, bm = int(cmp_df["AIC"].idxmin()), int(cmp_df["MAPE test (%)"].idxmin())
        st.markdown(f"Model terbaik (AIC terkecil): **{cmp_df['Model'][bi]}** &nbsp;|&nbsp; MAPE uji terkecil: **{cmp_df['Model'][bm]}**")

# ----------------------------------------------------------------- 6
with tabs[5]:
    head(f"Langkah 6. Peramalan {horizon} hari ke depan dengan {name}")
    with st.expander("Penjelasan singkat"):
        st.markdown("Ke depan tidak ada data baru, jadi **tebakan kemarin dipakai sebagai pengganti kenyataan** dan kesalahan masa depan dianggap 0. "
                    "Selang 95% dihitung dari bobot ψ yang dijumlah kumulatif sebanyak d kali (Ψ):")
        st.latex(r"SE_h=\sqrt{\sigma^2\sum_{j=0}^{h-1}\Psi_j^2},\qquad \hat y_h \pm 1{,}96\,SE_h")
    last = y[-1]
    show_n = 60
    with card():
        ctitle("Grafik ramalan", "Selang 95% melebar karena ketidakpastian menumpuk tiap hari.")
        fg = go.Figure()
        fg.add_scatter(x=dates[-show_n:], y=y[-show_n:], name="Aktual", line=dict(color=C_DATA, width=2))
        ti2 = dates[res["yi"]][res["mask"]]
        fg.add_scatter(x=ti2, y=res["yhat"][res["mask"]], name="Tebakan 1 hari (data uji)", line=dict(color=C_TEST, width=1.5))
        fx = [dates[-1]] + list(fc["Tanggal"])
        fg.add_scatter(x=fx, y=[last] + list(fc["Atas"]), line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
        fg.add_scatter(x=fx, y=[last] + list(fc["Bawah"]), line=dict(width=0), mode="lines", fill="tonexty", fillcolor=C_BAND, name="Selang 95%", hoverinfo="skip")
        fg.add_scatter(x=fx, y=[last] + list(fc["Ramalan"]), name="Ramalan", line=dict(color=C_ACC, width=2.5), mode="lines+markers")
        fg.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified", yaxis_title="Rp/kg", legend=dict(orientation="h", y=1.08))
        show(fg)
    out = pd.DataFrame({"h": fc["h"], "Tanggal": fc["Tanggal"].dt.strftime("%d %b %Y"), "Δŷ": fc["zf"], "Forecast (Rp/kg)": fc["Ramalan"],
                        "SE": fc["SE"], "Batas bawah 95%": fc["Bawah"], "Batas atas 95%": fc["Atas"]})
    with card():
        ctitle("Tabel ramalan")
        st.dataframe(out.style.format({"Δŷ": "{:,.1f}", "Forecast (Rp/kg)": "{:,.0f}", "SE": "{:,.0f}", "Batas bawah 95%": "{:,.0f}", "Batas atas 95%": "{:,.0f}"}),
                     hide_index=True, width="stretch")
        st.download_button("Unduh ramalan (CSV)", out.to_csv(index=False).encode(), f"ramalan_{name}.csv", "text/csv")
    with st.expander("Bobot ψ dan perhitungan SE"):
        ps = pd.DataFrame({"h": fc["h"], "ψj": fc["psi"], "Ψj = Σψ": fc["Psi"], "Σ Ψ²": fc["cumPsi2"], "SE forecast": fc["SE"]})
        st.dataframe(ps.style.format({"ψj": "{:.4f}", "Ψj = Σψ": "{:.4f}", "Σ Ψ²": "{:.4f}", "SE forecast": "{:,.0f}"}), hide_index=True, width="stretch")
    st.caption("Selang melebar karena ketidakpastian menumpuk tiap hari. Ramalan jangka pendek jauh lebih dapat diandalkan.")
