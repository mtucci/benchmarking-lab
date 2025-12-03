import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

def confidence_intervals(data, ci=0.95):
    mu = data.mean()
    n = len(data)
    # Handle n < 2 to avoid division by zero / invalid std (ddof=1)
    if n < 2:
        return mu, mu
    sigma = data.std(ddof=1)
    alpha = 1 - ci
    se = sigma / np.sqrt(n)
    h = se * stats.t.ppf(1 - alpha / 2, df=n - 1)
    return mu - h, mu + h

def summary_stats(data):
    mu = data.mean()
    range_ = data.max() - data.min()
    max_dist_mean = np.abs(data - mu).max()
    variance = data.var(ddof=1) if len(data) > 1 else 0.0
    sigma = data.std(ddof=1) if len(data) > 1 else 0.0
    cv = sigma / mu if mu != 0 else np.nan
    std_error = sigma / np.sqrt(len(data)) if len(data) > 1 else 0.0
    ci_lower, ci_upper = confidence_intervals(data, ci=0.95)
    statistics = {
        "Mean (μ)": mu,
        "Range": range_,
        "Max distance from mean": max_dist_mean,
        "Variance (σ²)": variance,
        "Standard deviation (σ)": sigma,
        "Coefficient of variation (CV)": cv,
        "Standard error of the mean (SEM)": std_error,
        "Confidence interval 95%": (ci_lower, ci_upper),
        "Confidence interval width": ci_upper - ci_lower,
    }
    return statistics

def compare_stats(data1, data2):
    # Ratio of means
    mu1 = data1.mean()
    mu2 = data2.mean()
    ratio = mu1 / mu2 if mu2 != 0 else np.nan
    print(f"Ratio of means (μ1/μ2): {ratio:.3f}")

    # Overlap of 95% confidence intervals of the means
    ci1 = confidence_intervals(data1, ci=0.95)
    ci2 = confidence_intervals(data2, ci=0.95)
    overlap = max(0, min(ci1[1], ci2[1]) - max(ci1[0], ci2[0]))
    print(f"Confidence interval 1: ({ci1[0]:.5f}, {ci1[1]:.5f})")
    print(f"Confidence interval 2: ({ci2[0]:.5f}, {ci2[1]:.5f})")
    print(f"Overlap of 95% confidence intervals: {not ci1[1] < ci2[0] and not ci2[1] < ci1[0]}")

    # Two-Sample t-test (Welch's)
    t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)
    print(f"Two-sample t-test (Welch's): t-statistic = {t_stat:.3f}, p-value = {p_value}")

    # Mann-Whitney U test
    u_stat, p_value_u = stats.mannwhitneyu(data1, data2, alternative='two-sided')
    print(f"Mann-Whitney U test: U-statistic = {u_stat:.3f}, p-value = {p_value_u}")

def print_stats(stats):
    for k, v in stats.items():
        if isinstance(v, tuple):
            print(f"{k}: ({v[0]:.3f}, {v[1]:.3f})")
        else:
            print(f"{k}: {v:.3f}")

def get_colors(n):
    cmap = plt.get_cmap("cividis")
    return [cmap(0.2 + i / max(1, n - 1) * 0.6) for i in range(n)]

def plot_histogram(data_list, ax, overlay_normal=False, ci=None, bins=100):
    colors = get_colors(len(data_list))
    for i, data in enumerate(data_list):
        mu = data.mean()
        sigma = data.std(ddof=1) if len(data) > 1 else 0.0
        _, bin_edges, _ = ax.hist(data, bins=bins, density=True, alpha=0.8, color=colors[i], label=f"Sample {i+1}")

        # Only draw overlays (normal fit, mean, std, CIs) when a single histogram is plotted
        if len(data_list) == 1:
            if overlay_normal and len(data) > 1 and sigma > 0:
                x = np.linspace(bin_edges[0], bin_edges[-1], 400)
                normal_pdf = 1.0 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
                ax.plot(x, normal_pdf, linestyle="--", label=f"normal Sample {i+1}")
            ax.axvline(mu, color="lightcoral", linestyle="--", label=f"mean Sample {i+1}")
            if len(data) > 1 and sigma > 0:
                ax.axvline(mu - sigma, color="aquamarine", linestyle="--", label=f"μ-σ Sample {i+1}")
                ax.axvline(mu + sigma, color="aquamarine", linestyle="--", label=f"μ+σ Sample {i+1}")
            if ci is not None and len(data) > 1:
                lower, upper = confidence_intervals(data, ci=ci)
                ax.axvline(lower, color="orange", linestyle="--", label=f"{int(ci*100)}% CI low S{i+1}")
                ax.axvline(upper, color="orange", linestyle="--", label=f"{int(ci*100)}% CI high S{i+1}")

def histogram(data_or_list, save_to, overlay_normal=False, bins=100, figsize=(6, 4), ci=None):
    # Accept either a single ndarray or a sequence of ndarrays
    if isinstance(data_or_list, np.ndarray):
        data_list = [data_or_list]
    else:
        data_list = list(data_or_list)
    fig, ax = plt.subplots(figsize=figsize)
    plot_histogram(data_list, ax, overlay_normal=overlay_normal, ci=ci, bins=bins)
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    title = "Histogram of measurements" if len(data_list) == 1 else "Overlay of multiple histograms"
    ax.set_title(title)
    ax.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(save_to, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Histogram saved to {save_to}")

def plot_timeseries(data, ax, color='k', label=None):
    ax.plot(data, color=color, label=label)
    ax.set_xlabel("iteration")
    ax.set_ylabel("time")

def timeseries(data, save_to, figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    plot_timeseries(data, ax)
    ax.set_title("Measurements over time")
    fig.tight_layout()
    fig.savefig(save_to, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Time series plot saved to {save_to}")

def overlay_timeseries(data_list, save_to, figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    colors = get_colors(len(data_list))
    for i, data in enumerate(data_list):
        plot_timeseries(data, ax, color=colors[i], label=f"Series {i+1}")
    ax.set_title("Overlay of multiple time series")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_to, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Overlay time series plot saved to {save_to}")