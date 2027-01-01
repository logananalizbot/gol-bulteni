"""Premier Lig metrik testi. Mevcut bultene dokunmaz, veri dosyasi kaydetmez.
Veri: football-data.co.uk (gol, sut, korner, ilk yari) + xgtables.io (Understat xG)."""
import io, os, sys, itertools, urllib.request
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

YILLAR = [2021, 2022, 2023, 2024, 2025]
AD = ["Dixon-Coles", "Gol", "xG", "Isabetli sut", "Toplam sut", "Korner", "IY gol"]
SUTUN = [("FTHG", "FTAG"), ("xgh", "xga"), ("HST", "AST"), ("HS", "AS"), ("HC", "AC"), ("HTHG", "HTAG")]
YARI_OMUR = 365.0

def indir(url):
    istek = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(istek, timeout=60) as r:
        return pd.read_csv(io.BytesIO(r.read()), encoding="utf-8-sig", encoding_errors="replace")

def sezon_yukle(y):
    fd = indir(f"https://www.football-data.co.uk/mmz4281/{y%100:02d}{(y+1)%100:02d}/E0.csv")
    fd = fd.dropna(subset=["HomeTeam", "FTHG"]).copy()
    fd["tarih"] = pd.to_datetime(fd["Date"], dayfirst=True, format="mixed")
    xg = indir(f"https://www.xgtables.io/history/epl/{y}/fixtures.csv")
    xg["tarih"] = pd.to_datetime(xg["date"], utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    skor = xg["score"].astype(str).str.extract(r"(\d+)\D+(\d+)").astype(float)
    xg["g1"], xg["g2"] = skor[0], skor[1]
    for yeni, a, b in [("xgh", "home_published_xg", "home_xg"), ("xga", "away_published_xg", "away_xg")]:
        xg[yeni] = pd.to_numeric(xg[a], errors="coerce").fillna(pd.to_numeric(xg[b], errors="coerce"))
    # takim isimleri: ayni gun ve ayni skorlu maclardan otomatik eslestirme
    oy = {}
    for r in xg.itertuples():
        aday = fd[((fd.tarih - r.tarih).abs() <= pd.Timedelta(days=1)) & (fd.FTHG == r.g1) & (fd.FTAG == r.g2)]
        for a in aday.itertuples():
            for kaynak, hedef in [(r.home, a.HomeTeam), (r.away, a.AwayTeam)]:
                oy.setdefault(kaynak, {}).setdefault(hedef, 0)
                oy[kaynak][hedef] += 1
    isim = {k: max(v, key=v.get) for k, v in oy.items()}
    xg["HomeTeam"], xg["AwayTeam"] = xg.home.map(isim), xg.away.map(isim)
    m = fd.merge(xg[["HomeTeam", "AwayTeam", "xgh", "xga"]], on=["HomeTeam", "AwayTeam"], how="inner").dropna(subset=["xgh", "xga"])
    print(f"{y}/{y+1}: {len(fd)} mac, xG eslesen {len(m)}")
    if len(m) < 0.97 * len(fd):
        sys.exit("HATA: xG eslestirme eksik, sonuc uretilmedi. Bu ekrani gonder.")
    m["sezon"] = y
    kolon = ["tarih", "sezon", "HomeTeam", "AwayTeam"] + [c for cift in SUTUN for c in cift]
    return m[kolon]

def dc_uydur(gecmis, takimlar, simdi, x0):
    n = len(takimlar)
    h = gecmis.HomeTeam.map(takimlar).values
    a = gecmis.AwayTeam.map(takimlar).values
    x, y = gecmis.FTHG.values.astype(float), gecmis.FTAG.values.astype(float)
    w = 0.5 ** ((simdi - gecmis.tarih).dt.days.values / YARI_OMUR)
    s00, s01, s10, s11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)
    def kayip(p):
        att, sav, ev, taban, rho = p[:n], p[n:2*n], p[2*n], p[2*n+1], p[2*n+2]
        lh = np.exp(taban + ev + att[h] - sav[a])
        la = np.exp(taban + att[a] - sav[h])
        t = np.ones_like(lh)
        t[s00] = 1 - lh[s00] * la[s00] * rho
        t[s01] = 1 + lh[s01] * rho
        t[s10] = 1 + la[s10] * rho
        t[s11] = 1 - rho
        t = np.clip(t, 1e-6, None)
        deger = -np.sum(w * (np.log(t) + x * np.log(lh) - lh + y * np.log(la) - la)) + np.sum(att**2) + np.sum(sav**2)
        # turev
        dh, da, dr = x - lh, y - la, np.zeros_like(lh)
        dh[s00] -= lh[s00] * la[s00] * rho / t[s00]; da[s00] -= lh[s00] * la[s00] * rho / t[s00]
        dr[s00] = -lh[s00] * la[s00] / t[s00]
        dh[s01] += lh[s01] * rho / t[s01]; dr[s01] = lh[s01] / t[s01]
        da[s10] += la[s10] * rho / t[s10]; dr[s10] = la[s10] / t[s10]
        dr[s11] = -1 / t[s11]
        dh, da, dr = w * dh, w * da, w * dr
        g = np.zeros_like(p)
        g[:n] = -(np.bincount(h, dh, n) + np.bincount(a, da, n)) + 2 * att
        g[n:2*n] = np.bincount(a, dh, n) + np.bincount(h, da, n) + 2 * sav
        g[2*n] = -dh.sum(); g[2*n+1] = -(dh.sum() + da.sum()); g[2*n+2] = -dr.sum()
        return deger, g
    sinir = [(-2, 2)] * (2*n) + [(-1, 1), (-1, 1), (-0.2, 0.2)]
    return minimize(kayip, x0, jac=True, bounds=sinir, method="L-BFGS-B").x

def hazirla(veri):
    takimlar = {t: i for i, t in enumerate(sorted(set(veri.HomeTeam) | set(veri.AwayTeam)))}
    n = len(takimlar)
    x0 = np.zeros(2*n + 3)
    satirlar, son = [], None
    for tarih, gun in veri.groupby("tarih"):
        gecmis = veri[veri.tarih < tarih]
        if len(gecmis) < 100:
            continue
        if son is None or (tarih - son).days >= 7:
            x0, son = dc_uydur(gecmis, takimlar, tarih, x0), tarih
        w = 0.5 ** ((tarih - gecmis.tarih).dt.days / YARI_OMUR)
        for r in gun.itertuples():
            ev = gecmis.HomeTeam == r.HomeTeam
            dep = gecmis.AwayTeam == r.AwayTeam
            top = lambda t: ((gecmis.HomeTeam == t) | (gecmis.AwayTeam == t)).sum()
            if top(r.HomeTeam) < 10 or top(r.AwayTeam) < 10 or ev.sum() < 5 or dep.sum() < 5:
                continue
            h, a = takimlar[r.HomeTeam], takimlar[r.AwayTeam]
            lh = [np.exp(x0[2*n+1] + x0[2*n] + x0[h] - x0[n+a])]
            la = [np.exp(x0[2*n+1] + x0[a] - x0[n+h])]
            gol_ev = np.average(gecmis.FTHG, weights=w)
            gol_dep = np.average(gecmis.FTAG, weights=w)
            for hk, ak in SUTUN:
                lig_h = np.average(gecmis[hk], weights=w)
                lig_a = np.average(gecmis[ak], weights=w)
                lh.append(gol_ev * np.average(gecmis[hk][ev], weights=w[ev]) / lig_h
                          * np.average(gecmis[hk][dep], weights=w[dep]) / lig_h)
                la.append(gol_dep * np.average(gecmis[ak][dep], weights=w[dep]) / lig_a
                          * np.average(gecmis[ak][ev], weights=w[ev]) / lig_a)
            satirlar.append((r.sezon, r.FTHG, r.FTAG, x0[2*n+2], lh, la))
    sez, g1, g2, rho, LH, LA = map(np.array, zip(*satirlar))
    return sez, g1, g2, rho, LH, LA

I, J = np.indices((11, 11))
MARKET = [("MS 1", I > J), ("MS X", I == J), ("MS 2", I < J), ("1.5 ust", I + J > 1),
          ("2.5 ust", I + J > 2), ("3.5 ust", I + J > 3), ("KG var", (I > 0) & (J > 0))]

def olasilik(lh, la, rho):
    """lh, la: (kombinasyon, mac) -> (market, kombinasyon, mac)"""
    k = np.arange(11)
    lh, la = np.clip(lh, 0.05, 6), np.clip(la, 0.05, 6)
    ph = np.exp(k * np.log(lh)[..., None] - lh[..., None] - gammaln(k + 1))
    pa = np.exp(k * np.log(la)[..., None] - la[..., None] - gammaln(k + 1))
    duzelt = {(0, 0): -lh * la * rho, (0, 1): lh * rho, (1, 0): la * rho, (1, 1): -rho * np.ones_like(lh)}
    toplam = ph.sum(-1) * pa.sum(-1)
    cikti = []
    for _, M in MARKET:
        p = ((ph @ M.astype(float)) * pa).sum(-1)
        for (i, j), d in duzelt.items():
            if M[i, j]:
                p = p + ph[..., i] * pa[..., j] * d
        cikti.append(p / toplam)
    return np.array(cikti)

def hata(W, LH, LA, rho, y):
    """Her kombinasyon ve mac icin Brier hatasi (dusuk iyi)."""
    parcalar = []
    for b in range(0, len(W), 100):
        p = olasilik(W[b:b+100] @ LH.T, W[b:b+100] @ LA.T, rho)
        parcalar.append(((p - y[:, None, :]) ** 2).mean(0))
    return np.concatenate(parcalar)

def tarif(w):
    return " + ".join(f"%{round(v*100)} {AD[i]}" for i, v in enumerate(w) if v > 0)

def main():
    veri = pd.concat([sezon_yukle(y) for y in YILLAR]).dropna().sort_values("tarih").reset_index(drop=True)
    sez, g1, g2, rho, LH, LA = hazirla(veri)
    y = np.array([M[np.minimum(g1, 10).astype(int), np.minimum(g2, 10).astype(int)] for _, M in MARKET]).astype(float)
    # agirliklar %10 adimla, toplam %100
    W = np.array([np.bincount(c, minlength=7) for c in itertools.combinations_with_replacement(range(7), 10)]) / 10
    ara, ele, sinav = np.isin(sez, [2022, 2023]), sez == 2024, sez == 2025
    sec = lambda m: (LH[m], LA[m], rho[m], y[:, m])
    h_ara = hata(W, *sec(ara)).mean(1)
    ilk = np.argsort(h_ara)[:100]
    kazanan = ilk[np.argmin(hata(W[ilk], *sec(ele)).mean(1))]
    dc = np.eye(7)[0]
    ikili = np.array([dc, W[kazanan]])
    h = hata(ikili, *sec(sinav))
    fark = h[0] - h[1]
    rng = np.random.default_rng(1)
    boot = [fark[rng.integers(0, len(fark), len(fark))].mean() for _ in range(5000)]
    alt, ust = np.percentile(boot, [2.5, 97.5])

    s = ["# Premier Lig metrik testi", f"Denenen kombinasyon: {len(W)}",
         f"Mac: arama {ara.sum()}, eleme {ele.sum()}, sinav {sinav.sum()}", "",
         "## Tek tek metrikler (arama hatasi, dusuk iyi)"]
    tek = hata(np.eye(7), *sec(ara)).mean(1)
    s += [f"- {AD[i]}: {tek[i]:.5f}" for i in np.argsort(tek)]
    s += ["", "## Kazanan formul", tarif(W[kazanan]), "", "## Sinav (2025/26, bir kez)",
          f"- Dixon-Coles hatasi: {h[0].mean():.5f}", f"- Kazanan hatasi: {h[1].mean():.5f}",
          f"- Fark: {fark.mean():.5f} (%95 aralik {alt:.5f} / {ust:.5f})"]
    s.append("**SONUC: Kazanan belirgin daha iyi**" if alt > 0 else
             "**SONUC: Kazanan belirgin daha kotu**" if ust < 0 else
             "**SONUC: Fark sans sinirinda, kanitlanmadi**")
    s += ["", "## %70 ve ustu tahminler (sinav)", "| Formul | Tahmin | Tutan |", "|---|---|---|"]
    p = olasilik(ikili @ LH[sinav].T, ikili @ LA[sinav].T, rho[sinav])
    for k, ad in enumerate(["Dixon-Coles", "Kazanan"]):
        secim = np.concatenate([p[:, k].ravel(), 1 - p[:, k].ravel()])
        gercek = np.concatenate([y[:, sinav].ravel(), 1 - y[:, sinav].ravel()])
        m = secim >= 0.70
        s.append(f"| {ad} | {m.sum()} | %{100*gercek[m].mean():.1f} |")
    i25 = [ad for ad, _ in MARKET].index("2.5 ust")
    gercek = y[i25, sinav]
    s += ["", "## 2.5 UST (sinav 2025/26)",
          f"Toplam {len(gercek)} mac, 2.5 ust biten {int(gercek.sum())} (%{100*gercek.mean():.1f})", "",
          "| Formul | Dedigi yuzde | Mac | 2.5 ust tutan | Tutma |", "|---|---|---|---|---|"]
    for k, ad in enumerate(["Kazanan", "Dixon-Coles"]):
        tahmin = p[i25, 1 if ad == "Kazanan" else 0]
        for esik in [0.50, 0.55, 0.60, 0.65, 0.70]:
            m = tahmin >= esik
            oran = f"%{100*gercek[m].mean():.1f}" if m.sum() else "-"
            s.append(f"| {ad} | %{round(esik*100)} ve ustu | {m.sum()} | {int(gercek[m].sum())} | {oran} |")
    metin = "\n".join(s)
    print(metin)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(metin + "\n")

if __name__ == "__main__":
    main()
