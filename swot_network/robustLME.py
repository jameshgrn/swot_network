"""
robustLME.py
------------
Optimized robust linear mixed-effects modeling using R's robustlmm::rlmer.
This version:
- Loads R packages once per worker (no reload spam)
- Reuses persistent R environments
- Silences R messages and warnings
- Frees R memory after each model
"""
# print("robustLMEE imported in PID:", __import__('os').getpid())

# import joblib
# joblib.parallel.parallel.BatchedCalls.__del__ = lambda self: None  # disables persistent pool reuse

import numpy as np
import pandas as pd
import warnings
import multiprocessing
from math import erf, sqrt
from joblib import Parallel, delayed
import contextlib
import gc





# === rpy2 setup ===
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, conversion
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
import rpy2.rinterface_lib.callbacks

# Silence R console chatter completely
rpy2.rinterface_lib.callbacks.consolewrite_print = lambda x: None

# ro.r('.libPaths()')

# --- Load R packages (no installation here) ---
# load packages (assumes preinstalled)
robustlmm = importr("robustlmm")
lme4 = importr("lme4")
MASS      = importr("MASS")   # for rlm()
stats     = importr("stats")
# ro.r('''
# suppressMessages({
#   library(robustlmm)
#   library(lme4)
#   library(codetools)
# })
# ''')

# Add a stable R library path (fix codetools reinstallation)
# ro.r('''
# .libPaths(c("/opt/homebrew/lib/R/4.5/site-library", .libPaths()))
# suppressMessages({
#   if (!require("robustlmm")) install.packages("robustlmm", repos="https://cloud.r-project.org")
#   if (!require("lme4")) install.packages("lme4", repos="https://cloud.r-project.org")
#   if (!require("codetools")) install.packages("codetools", repos="https://cloud.r-project.org")
#   library(robustlmm)
#   library(lme4)
# })
# ''')

# Prepare R helper objects once globally
fixef_r = ro.r("fixef")
vcov_r_fun = ro.r("vcov")
as_matrix = ro.r("as.matrix")
ranef_fun = ro.r("ranef")
r_formula = ro.r("z ~ x + (x | time)")
control = ro.r('lmerControl(optimizer="bobyqa", optCtrl=list(maxfun=1e5))')

# Global converter
converter = conversion.Converter("pandas_converter", template=conversion.get_conversion()) + pandas2ri.converter


# --- Helper math ---
def _norm_cdf(x): return 0.5 * (1.0 + erf(x / sqrt(2.0)))


# === GLOBALS (shared in module) ===
_r_initialized = False

def init_r_environment():
    """Initialize R session (safe for reuse across processes)."""
    print('global initialized1')
    global _r_initialized
    
    if _r_initialized:
        return  # already initialized

    import rpy2.robjects as ro
    from rpy2.robjects.packages import importr
    import rpy2.rinterface_lib.callbacks

    # Silence R output
    rpy2.rinterface_lib.callbacks.consolewrite_print = lambda x: None

    # Ensure robustlmm & lme4 are loaded (assumes preinstalled)
    ro.r('suppressMessages({library(robustlmm); library(lme4)})')

    # Mark environment ready
    _r_initialized = True


# ============================================================================
# Robust model fit using persistent R session
# ============================================================================
def lme_robust_r(D, center=False, scale=False):
    """Fit: z ~ x + (x | time) in R via robustlmm::rlmer. Uses persistent R session."""
    # print('lme_robust_r1')
    # init_r_environment()  # <---- ensures R libraries are loaded
    # print('lme_robust_r2')
    data = D.copy()

    x_mean = data["x"].mean()
    x_std = data["x"].std(ddof=0)
    if center:
        data["x"] = data["x"] - x_mean
    if scale:
        data["x"] = data["x"] / (x_std if x_std > 0 else 1.0)

    with localconverter(converter):
        r_df = ro.conversion.py2rpy(data)
    # print('lme_robust_r3')
    # fit_r = ro.r["robustlmm::rlmer"](r_formula, data=r_df, control=control)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_r = robustlmm.rlmer(r_formula, data=r_df, control=control)
    # fit_r = robustlmm.rlmer(r_formula, data=r_df, control=control)

    # print('lme_robust_r4')
    try:
        conv_check = bool(ro.r("is.null")(fit_r.rx2("optinfo").rx2("conv").rx2("lme4").rx2("messages"))[0])
    except Exception:
        conv_check = True
    # print('lme_robust_r5')
    return {"fit_r": fit_r, "x_mean": x_mean, "x_std": x_std, "converged": conv_check}


def fit_simple_robust_R(df):
    """
    Fallback for sections with only 1 time level.
    Uses MASS::rlm(z ~ x, data=...).
    Returns dict matching the mixed-model output shape.
    """
    with localconverter(converter):
        r_df = ro.conversion.py2rpy(df)

    # robust regression in R
    fit_r = MASS.rlm(ro.r("z ~ x"), data=r_df)

    # extract coef and (optionally) SE via summary
    summ = stats.summary(fit_r)
    coefs = np.array(summ.rx2("coefficients"))
    # rows: (Intercept), x; cols: Estimate, Std. Error, ...
    intercept = float(coefs[0, 0])
    slope     = float(coefs[1, 0])
    se_slope  = float(coefs[1, 1])

    # we didn't scale/center here, so nothing to rescale
    # slope fraction: all groups share same slope -> 1 if positive, 0 if negative
    slope_frac = 1.0 if slope > 0 else 0.0 if slope < 0 else 0.5

    # p-value: MASS::rlm doesn't give classic p, so set to NaN
    p_slope = np.nan

    return {
        "slope": slope,
        "se": se_slope,
        "p": p_slope,
        "slope_frac": slope_frac,
        "conv": True,
    }

# ============================================================================
# Extract rescaled fixed effects
# ============================================================================
def rescale_fixed_effects_from_r(fit_r, x_mean, x_std, z=1.96):
    """Extract & rescale coefficients from robustlmm::rlmer fit."""
    # print('rescale_fixed_effects_from_r1')
    with localconverter(converter):
        fe_r_obj = ro.conversion.rpy2py(fixef_r(fit_r))
        vcov_r_obj = ro.conversion.rpy2py(as_matrix(vcov_r_fun(fit_r)))
    # print('rescale_fixed_effects_from_r2')
    # fe_names = list(fe_r_obj.index)
    # fe_vals = fe_r_obj.to_numpy(dtype=float)
    # vcov = np.array(vcov_r_obj, dtype=float)
    # --- Safe extraction of fixed effect names and values ---
    if hasattr(fe_r_obj, "index"):
        # Pandas Series (usual case)
        fe_names = list(fe_r_obj.index)
        fe_vals = fe_r_obj.to_numpy(dtype=float)
    else:
        # Try to get coefficient names from R directly
        try:
            r_names = ro.r("names")(fixef_r(fit_r))
            fe_names = [str(n) for n in list(r_names)] if len(r_names) > 0 else [
                f"b{i}" for i in range(len(fe_r_obj))
            ]
        except Exception as e:
            print(f"[warn] could not extract fixef names: {e}")
            fe_names = [f"b{i}" for i in range(len(fe_r_obj))]

        fe_vals = np.array(fe_r_obj, dtype=float)

    # --- Safe extraction of variance–covariance matrix ---
    try:
        vcov = np.array(vcov_r_obj, dtype=float)
    except Exception as e:
        print(f"[warn] could not convert vcov to numpy: {e}")
        vcov = np.atleast_2d(vcov_r_obj)
        # print('rescale_fixed_effects_from_r3')

    def safe_sqrt(v, tol=1e-12):
        return np.sqrt(v) if v > 0 else (0 if abs(v) < tol else np.nan)

    intercept_name = "(Intercept)" if "(Intercept)" in fe_names else fe_names[0]
    i_int = fe_names.index(intercept_name)
    i_x = fe_names.index("x")

    b_s, var_b_s = fe_vals[i_x], vcov[i_x, i_x]
    se_b_s = safe_sqrt(var_b_s)
    beta_orig = b_s / x_std
    se_beta_orig = se_b_s / x_std
    ci_beta = (beta_orig - z * se_beta_orig, beta_orig + z * se_beta_orig)

    a_s = fe_vals[i_int]
    var_a_s, cov_ab = vcov[i_int, i_int], vcov[i_int, i_x]
    var_b_s = vcov[i_x, i_x]
    a_orig = a_s - b_s * x_mean / x_std
    var_a_orig = var_a_s + (x_mean / x_std) ** 2 * var_b_s - 2 * (x_mean / x_std) * cov_ab
    se_a_orig = safe_sqrt(var_a_orig)
    ci_a = (a_orig - z * se_a_orig, a_orig + z * se_a_orig)

    p_slope = np.nan if se_beta_orig == 0 else 2 * (1 - _norm_cdf(abs(beta_orig / se_beta_orig)))

    return {
        "beta_orig": beta_orig,
        "se_beta_orig": se_beta_orig,
        "ci_beta_orig": ci_beta,
        "intercept_orig": a_orig,
        "se_intercept_orig": se_a_orig,
        "ci_intercept_orig": ci_a,
        "p_slope": p_slope,
    }


# ============================================================================
# Combine fit + extraction
# ============================================================================
def lme_results_robust(fit_info, D):
    # print('lme_results_robust1')
    fit_r = fit_info["fit_r"]
    x_mean, x_std = fit_info["x_mean"], fit_info["x_std"]
    # print('lme_results_robust2')
    rescaled = rescale_fixed_effects_from_r(fit_r, x_mean, x_std)
    # print('lme_results_robust3')
    num_frac = np.nan
    try:
        with localconverter(converter):
            re_list = ro.conversion.rpy2py(ranef_fun(fit_r))
        re_df = list(re_list.values())[0]
        if "x" in re_df.columns:
            group_slopes = rescaled["beta_orig"] + (re_df["x"].to_numpy() / x_std)
            pos, neg = (group_slopes > 0).sum(), (group_slopes < 0).sum()
            num_frac = pos / (pos + neg) if (pos + neg) > 0 else np.nan
    except Exception:
        num_frac = 1.0 if rescaled["beta_orig"] > 0 else 0.0
    # print('lme_results_robust4')

    # Cleanup R memory
    del fit_r
    ro.r("gc()")
    gc.collect()

    return (
        rescaled["beta_orig"],
        rescaled["se_beta_orig"],
        rescaled["p_slope"],
        num_frac,
        fit_info["converged"],
    )


# ============================================================================
# Wrappers for batch/parallel operation
# ============================================================================
def run_single_section(dfS, section_id):
    """Fit a single section safely with persistent R session."""
    # print('run_single_section1')

    try:
        # 1) if we don't have enough time levels, use simpler model
        if dfS["time"].nunique() == 1:
            simple = fit_simple_robust_R(dfS)
            return {
                "junction_id": dfS["junction_id"].iloc[0],
                "section_id": section_id,
                "slope": simple["slope"],
                "SE": simple["se"],
                "slopeP": simple["p"],
                "slopeF": simple["slope_frac"],
                "convergence": simple["conv"],
            }
        fit_info = lme_robust_r(dfS, center=True, scale=True)
        # print('run_single_section2')
        beta, se, p, slope_frac, conv = lme_results_robust(fit_info, dfS)
        # print('run_single_section3')
        return {
            "junction_id": dfS["junction_id"].iloc[0],
            "section_id": section_id,
            "slope": beta,
            "SE": se,
            "slopeP": p,
            "slopeF": slope_frac,
            "convergence": conv,
        }
    except Exception as e:
        return {
            "junction_id": dfS["junction_id"].iloc[0],
            "section_id": section_id,
            "slope": np.nan,
            "SE": np.nan,
            "slopeP": np.nan,
            "slopeF": np.nan,
            "convergence": False,
            "error": str(e),
        }


def parallel_lmme(df_swot_nodes, returndf=True, save=True, **input):
    """Parallelized robust LMM fitting using persistent R workers."""
    # print('parallel_lmme1')
    if save:
        assert "directory" in input and "continent" in input
    # print('parallel_lmme2')
    unique_sections = (
        df_swot_nodes.drop_duplicates(["section_id", "cyclePass", "node_id"])
        .query("cyclePass > 2")[["junction_id", "section_id", "x", "z", "time", "distance"]]
    )
    # print('parallel_lmme 3')
    groups = unique_sections.groupby("section_id")
    n_jobs = min(2, multiprocessing.cpu_count())
    # print('parallel_lmme 4')
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10, timeout=None)(
        delayed(run_single_section)(gdf, gid) for gid, gdf in groups
    )
    results_df = pd.DataFrame(results)



    jun_sections = (
        df_swot_nodes.sort_values(["junction_id", "section_id", "distance"], ascending=False)
        [["junction_id", "section_id", "distance"]]
        .drop_duplicates(["junction_id", "section_id"])
    )

    merged = jun_sections.merge(
        results_df.rename(columns={"junction_id": "junction_id_src"}), on="section_id", how="left"
    )
    mask = merged["slope"].notna() & (merged["junction_id"] != merged["junction_id_src"])
    merged.loc[mask, "slope"] *= -1
    merged.loc[mask, "slopeF"] = 1 - merged.loc[mask, "slopeF"]
    merged.drop(columns=["junction_id_src"], inplace=True)

    if save:
        merged.to_csv(f"{input['directory']}output/{input['continent']}_junction_slope_values.csv", index=False)
    return merged if returndf else None

# ------------------------------------------------------------
# ------------------------------------------------------------
# previous version
# ------------------------------------------------------------
# ------------------------------------------------------------

# """
# robustLME.py
# ------------
# Robust linear mixed-effects fitting using R's robustlmm::rlmer,
# fully compatible with Jupyter and parallel Python execution.

# Functions:
#     - lme_robust_r(): fit model in R with conversion safety
#     - lme_results_robust(): extract rescaled fixed effects & diagnostics
# """
# from joblib import Parallel, delayed
# import multiprocessing

# # --- Silence R startup chatter from robustlmm / Rcpp ---
# import rpy2.rinterface_lib.callbacks
# import contextlib

# # Mute all console output from R during package loading
# @contextlib.contextmanager
# def quiet_r_console():
#     old_console = rpy2.rinterface_lib.callbacks.consolewrite_print
#     rpy2.rinterface_lib.callbacks.consolewrite_print = lambda x: None
#     try:
#         yield
#     finally:
#         rpy2.rinterface_lib.callbacks.consolewrite_print = old_console


# import numpy as np
# import pandas as pd
# import warnings
# from math import erf, sqrt

# import rpy2.robjects as ro
# from rpy2.robjects import pandas2ri, conversion
# from rpy2.robjects.conversion import localconverter
# from rpy2.robjects.packages import importr

# ro.r('install.packages("codetools", repos = "https://cloud.r-project.org")')

# # rpy2.rinterface_lib.callbacks.consolewrite_print = lambda x: None

# # ============================================================================
# # Utility functions
# # ============================================================================

# def _norm_cdf(x):
#     """Standard normal cumulative distribution function."""
#     return 0.5 * (1.0 + erf(x / sqrt(2.0)))


# def rescale_fixed_effects_from_r(fit_r, x_name_in_R, x_mean, x_std, z=1.96):
#     """
#     Take an R rlmer fit, pull fixef + vcov, and return slope/intercept
#     on original x units.
#     """
#     converter = conversion.Converter("pandas_converter", template=conversion.get_conversion()) + pandas2ri.converter

#     fixef_r = ro.r("fixef")
#     vcov_r_fun = ro.r("vcov")
#     as_matrix = ro.r("as.matrix")

#     with localconverter(converter):
#         fe_r_obj = ro.conversion.rpy2py(fixef_r(fit_r))
#         vcov_r_obj = ro.conversion.rpy2py(as_matrix(vcov_r_fun(fit_r)))

#     # --- handle fixed effects
#     if hasattr(fe_r_obj, "index"):
#         fe_names = list(fe_r_obj.index)
#         fe_vals = fe_r_obj.to_numpy(dtype=float)
#     else:
#         r_names = list(ro.r("names")(fixef_r(fit_r)))
#         fe_names = [str(n) for n in r_names]
#         fe_vals = np.array(fe_r_obj, dtype=float)

#     # --- handle vcov
#     if hasattr(vcov_r_obj, "values"):
#         vcov = np.array(vcov_r_obj.values, dtype=float)
#     else:
#         vcov = np.array(vcov_r_obj, dtype=float)

#     def safe_sqrt(var, tol=1e-12):
#         if var < 0 and abs(var) < tol:
#             return 0.0
#         elif var < 0:
#             return np.nan
#         return np.sqrt(var)

#     intercept_name = "(Intercept)" if "(Intercept)" in fe_names else fe_names[0]
#     i_int = fe_names.index(intercept_name)
#     i_x = fe_names.index(x_name_in_R)

#     # --- slope in scaled space
#     b_s = fe_vals[i_x]
#     var_b_s = vcov[i_x, i_x]
#     se_b_s = safe_sqrt(var_b_s)

#     beta_orig = b_s / x_std
#     se_beta_orig = se_b_s / x_std
#     ci_beta_orig = (beta_orig - z * se_beta_orig, beta_orig + z * se_beta_orig)

#     # --- intercept
#     alpha_s = fe_vals[i_int]
#     Var_alpha_s = vcov[i_int, i_int]
#     Cov_alpha_beta = vcov[i_int, i_x]
#     Var_beta_s = vcov[i_x, i_x]

#     alpha_orig = alpha_s - b_s * x_mean / x_std
#     Var_alpha_orig = (
#         Var_alpha_s
#         + (x_mean / x_std) ** 2 * Var_beta_s
#         - 2 * (x_mean / x_std) * Cov_alpha_beta
#     )
#     se_alpha_orig = safe_sqrt(Var_alpha_orig)
#     ci_alpha_orig = (alpha_orig - z * se_alpha_orig, alpha_orig + z * se_alpha_orig)

#     # --- Wald z & p-value
#     if se_beta_orig == 0 or np.isnan(se_beta_orig):
#         p_slope = np.nan
#     else:
#         z_slope = beta_orig / se_beta_orig
#         p_slope = 2 * (1 - _norm_cdf(abs(z_slope)))

#     return {
#         "beta_orig": float(beta_orig),
#         "se_beta_orig": float(se_beta_orig),
#         "ci_beta_orig": (float(ci_beta_orig[0]), float(ci_beta_orig[1])),
#         "intercept_orig": float(alpha_orig),
#         "se_intercept_orig": float(se_alpha_orig),
#         "ci_intercept_orig": (float(ci_alpha_orig[0]), float(ci_alpha_orig[1])),
#         "p_slope": float(p_slope) if not np.isnan(p_slope) else np.nan,
#     }


# # ============================================================================
# # Model fitting
# # ============================================================================

# def lme_robust_r(D, center=False, scale=False, ignore_warnings=True):
#     """
#     Fit: z ~ x + (x | time) in R via robustlmm::rlmer.
#     Safe for Jupyter and multiprocessing.
#     """
#     converter = conversion.Converter("pandas_converter", template=conversion.get_conversion()) + pandas2ri.converter

#     data = D.copy()

#     # --- preprocess
#     x_mean = data["x"].mean()
#     x_std = data["x"].std(ddof=0)
#     if center:
#         data["x"] = data["x"] - x_mean
#     if scale:
#         std_used = x_std if x_std > 0 else 1.0
#         data["x"] = data["x"] / std_used
#         x_std_used = x_std
#     else:
#         x_std_used = x_std

#     # --- convert data to R dataframe safely
#     with localconverter(converter):
#         r_df = ro.conversion.py2rpy(data)

#     # --- import packages inside converter context
#     # temporarily silence R console output
#     # old_console = rpy2.rinterface_lib.callbacks.consolewrite_print
#     # rpy2.rinterface_lib.callbacks.consolewrite_print = lambda x: None

#     with quiet_r_console():
#         with localconverter(converter):
#             robustlmm = importr("robustlmm")
#             lme4 = importr("lme4")

#     # # restore console printing
#     # rpy2.rinterface_lib.callbacks.consolewrite_print = old_console

#     r_formula = ro.r("z ~ x + (x | time)")
#     control = lme4.lmerControl(optimizer="bobyqa", optCtrl=ro.r("list(maxfun=1e5)"))

#     if ignore_warnings:
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore")
#             fit_r = robustlmm.rlmer(r_formula, data=r_df, control=control)
#     else:
#         fit_r = robustlmm.rlmer(r_formula, data=r_df, control=control)

#     # --- convergence
#     try:
#         conv_check = bool(ro.r("is.null")(fit_r.rx2("optinfo").rx2("conv").rx2("lme4").rx2("messages"))[0])
#     except Exception:
#         conv_check = True

#     return {
#         "fit_r": fit_r,
#         "x_mean": x_mean,
#         "x_std": x_std_used,
#         "center": center,
#         "scale": scale,
#         "data_used": data,
#         "converged": conv_check,
#     }


# # ============================================================================
# # Results extraction
# # ============================================================================

# def lme_results_robust(fit_info, D, print_results=False):
#     """
#     Extract and rescale fixed effects from R robustlmm::rlmer fit.
#     Computes p-values, CIs, and positive slope fractions.
#     """
#     converter = conversion.Converter("pandas_converter", template=conversion.get_conversion()) + pandas2ri.converter

#     fit_r = fit_info["fit_r"]
#     x_mean = fit_info["x_mean"]
#     x_std = fit_info["x_std"]
#     conv = fit_info.get("converged", None)

#     rescaled = rescale_fixed_effects_from_r(
#         fit_r,
#         x_name_in_R="x",
#         x_mean=x_mean,
#         x_std=x_std,
#     )

#     # --- prediction
#     if "distance" in D.columns:
#         pred_orig = rescaled["beta_orig"] * D["distance"].unique() + rescaled["intercept_orig"]
#     else:
#         pred_orig = None

#     # --- random effects
#     ranef_fun = ro.r("ranef")
#     num_frac = np.nan
#     num_positive = num_negative = num_zero = 0

#     try:
#         with localconverter(converter):
#             re_list = ro.conversion.rpy2py(ranef_fun(fit_r))

#         if isinstance(re_list, dict):
#             re_df = list(re_list.values())[0]
#         else:
#             re_df = re_list

#         if hasattr(re_df, "columns") and "x" in re_df.columns:
#             group_slopes = rescaled["beta_orig"] + (re_df["x"].to_numpy() / x_std)
#             num_positive = (group_slopes > 0).sum()
#             num_negative = (group_slopes < 0).sum()
#             num_zero = (group_slopes == 0).sum()
#             denom = num_positive + num_negative
#             num_frac = num_positive / denom if denom > 0 else np.nan

#     except Exception as e:
#         print(f"[warn] failed to extract ranef: {e}")

#     if np.isnan(num_frac):
#         if rescaled["beta_orig"] > 0:
#             num_frac = 1.0
#         elif rescaled["beta_orig"] < 0:
#             num_frac = 0.0
#         else:
#             num_frac = 0.5

#     if print_results:
#         print("Model (R robustlmm::rlmer) fitted.")
#         print(f"Convergence: {conv}")
#         print(f"Slope (original units):     {rescaled['beta_orig']:.3e} | SE: {rescaled['se_beta_orig']:.3e}")
#         print(f"Slope CI 95%:               {rescaled['ci_beta_orig'][0]:.3e} ... {rescaled['ci_beta_orig'][1]:.3e}")
#         print(f"Intercept (original units): {rescaled['intercept_orig']:.3e} | SE: {rescaled['se_intercept_orig']:.3e}")
#         print(f"Intercept CI 95%:           {rescaled['ci_intercept_orig'][0]:.3e} ... {rescaled['ci_intercept_orig'][1]:.3e}")
#         print(f"p (Wald, slope):            {rescaled['p_slope']}")
#         print(f"Positive slope fraction:    {num_frac:.2f}")

#     return (
#         rescaled["beta_orig"],
#         rescaled["se_beta_orig"],
#         rescaled["p_slope"],
#         num_frac,
#         pred_orig,
#         conv,
#     )

# def run_single_section(dfS, section_id):
#     """Wrapper to run model and collect outputs safely"""
#     try:
#         fit_info = lme_robust_r(dfS, center=True, scale=True)
#         beta, se, p, slope_frac, pred, conv = lme_results_robust(
#             fit_info, dfS, print_results=False)

#         return {
#             "junction_id":dfS['junction_id'].iloc[0],
#             "section_id": section_id,
#             "slope": beta,
#             "SE": se,
#             "slopeP": p,
#             "slopeF": slope_frac,
#             "convergence": conv,
#         }
#     except Exception as e:
#         return {
#             "junction_id":dfS['junction_id'].iloc[0],
#             "section_id": section_id,
#             "slope": np.nan,
#             "SE": np.nan,
#             "slopeP": np.nan,
#             "slopeF": np.nan,
#             "convergence": False,
#             "error": str(e),
#         }

# def parallel_lmme(df_swot_nodes, returndf = True, save = True, **input):
#     if save == True:
#         assert 'directory' in input, "Error: 'directory' is a required keyword argument, when using save == True."
#         assert 'continent' in input, "Error: 'continent' is a required keyword argument, when using save == True."

#     unique_sections = df_swot_nodes.drop_duplicates(subset = ['section_id', 'cyclePass', 'node_id'], keep='first')
#     unique_sections = unique_sections[(unique_sections['cyclePass'] > 2)]
#     unique_sections = unique_sections[['junction_id', 'section_id', 'x', 'z', 'time', 'distance']]
#     # unique_sections = unique_sections[unique_sections['section_id'].isin([4369, 3432])]
#     unique_sections_g = unique_sections.groupby('section_id')
    
    
#     # Number of parallel workers (adjust to CPU count)
#     n_jobs = min(3, multiprocessing.cpu_count())

#     # Run in parallel
#     results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
#         delayed(run_single_section)(gdf, gid) for gid, gdf in unique_sections_g
#     )

#     # Combine into DataFrame
#     results_df = pd.DataFrame(results)
    
#     df_swot_nodes = df_swot_nodes.sort_values(['junction_id', 'section_id', 'distance'], ascending = False)
#     jun_sections  = df_swot_nodes[['junction_id','section_id', 'distance']].drop_duplicates(subset = ['junction_id','section_id'], keep='first')

#     merged = jun_sections.merge(results_df.rename(columns={"junction_id": "junction_id_src"}), on = 'section_id', how ='left')
#     mask = (
#         merged["slope"].notna()  # we actually found data
#         & (merged["junction_id"] != merged["junction_id_src"])
#     )

#     merged.loc[mask, "slope"]      = -merged.loc[mask, "slope"]
#     merged.loc[mask, "slopeF"]     = 1 - merged.loc[mask, "slopeF"]
#     # 5. (optional) drop the source junction column if you don’t need it
#     merged = merged.drop(columns=["junction_id_src"])
#     if save == True:
#         # merged.to_csv()
#         merged.to_csv(input['directory'] + f'output/{input['continent']}_junction_slope_values.csv')
        
#     if returndf == True:
#         return merged