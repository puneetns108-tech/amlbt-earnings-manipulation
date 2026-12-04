"""Feature construction for the Compustat-AAER panel (Bao et al., 2020).

AI disclosure: this file was generated with Claude (Anthropic).

Every index compares fiscal year t with fiscal year t-1 of the same firm.
Column names are the Compustat mnemonics used in the source CSV.
"""
import numpy as np
import pandas as pd

BENEISH = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"]
ADDED = ["REC_GROWTH", "INV_GROWTH", "ROA", "SOFT_ASSETS", "LEVERAGE", "GROSS_MARGIN"]
EXTENDED = BENEISH + ADDED

# Published coefficients (Beneish, 1999)
INTERCEPT = -4.84
COEF = {"DSRI": 0.920, "GMI": 0.528, "AQI": 0.404, "SGI": 0.892,
        "DEPI": 0.115, "SGAI": -0.172, "TATA": 4.679, "LVGI": -0.327}
PUBLISHED_CUTOFF = -1.78

LAGGED = ["fyear", "sale", "rect", "cogs", "invt", "act", "ppegt", "at", "dp",
          "lct", "dltt", "che", "dlc", "txp"]


def _div(a, b):
    """Element-wise a / b, with NaN where the result is undefined."""
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def build_panel(raw: pd.DataFrame):
    """Return (clean panel, attrition counts)."""
    d = raw.sort_values(["gvkey", "fyear"]).reset_index(drop=True)
    p = d.groupby("gvkey")[LAGGED].shift(1)
    has_prev = p["fyear"].eq(d["fyear"] - 1)

    gm, gm_p = _div(d.sale - d.cogs, d.sale), _div(p.sale - p.cogs, p.sale)
    aq = 1 - _div(d.act + d.ppegt, d["at"])
    aq_p = 1 - _div(p.act + p.ppegt, p["at"])
    dep, dep_p = _div(d.dp, d.dp + d.ppegt), _div(p.dp, p.dp + p.ppegt)
    lev, lev_p = _div(d.lct + d.dltt, d["at"]), _div(p.lct + p.dltt, p["at"])

    f = pd.DataFrame(index=d.index)
    f["DSRI"] = _div(_div(d.rect, d.sale), _div(p.rect, p.sale))
    f["GMI"] = _div(gm_p, gm)
    f["AQI"] = _div(aq, aq_p)                       # adapted: gross PP&E
    f["SGI"] = _div(d.sale, p.sale)
    f["DEPI"] = _div(dep_p, dep)                    # adapted: gross PP&E
    f["SGAI"] = 1.0                                 # no SG&A item in the file
    wc_change = ((d.act - p.act) - (d.che - p.che)) - (
        (d.lct - p.lct) - (d.dlc - p.dlc) - (d.txp - p.txp))
    f["TATA"] = _div(wc_change - d.dp, d["at"])     # adapted: balance-sheet accruals
    f["LVGI"] = _div(lev, lev_p)

    f["REC_GROWTH"] = _div(d.rect - p.rect, p.rect)
    f["INV_GROWTH"] = _div(d.invt - p.invt, p.invt)
    f["ROA"] = _div(d.ni, d["at"])
    f["SOFT_ASSETS"] = d["soft_assets"]
    f["LEVERAGE"] = lev
    f["GROSS_MARGIN"] = gm

    # helpers for the sensitivity analysis, not model inputs
    f["TATA_RSST"] = d["ch_rsst"]
    f["AQ_NONPOSITIVE"] = ((aq <= 0) | (aq_p <= 0)).astype(int)

    out = pd.concat([d[["gvkey", "fyear", "misstate", "p_aaer"]], f], axis=1)
    defined = out[BENEISH].notna().all(axis=1)
    keep = has_prev & defined
    counts = {
        "raw_rows": int(len(d)),
        "raw_positives": int(d.misstate.sum()),
        "raw_firms": int(d.gvkey.nunique()),
        "dropped_no_previous_year": int((~has_prev).sum()),
        "dropped_undefined_index": int((has_prev & ~defined).sum()),
        "kept_rows": int(keep.sum()),
        "kept_positives": int(out.loc[keep, "misstate"].sum()),
        "kept_firms": int(out.loc[keep, "gvkey"].nunique()),
        "share_nonpositive_asset_quality": float(out.loc[keep, "AQ_NONPOSITIVE"].mean()),
    }
    return out.loc[keep].reset_index(drop=True), counts


def m_score(X: pd.DataFrame) -> np.ndarray:
    """Approximate M-Score on a frame holding the eight index columns."""
    return INTERCEPT + sum(COEF[c] * X[c].to_numpy(float) for c in BENEISH)
