import matplotlib.pyplot as plt
import plotly.graph_objects as go

def style_matplotlib_dark(fig):
    fig.patch.set_facecolor("#0E1117")
    for ax in fig.axes:
        ax.set_facecolor("#0E1117")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#33363A")
        ax.title.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
    return fig

def plot_scatter_truth_pred(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(y_true, y_pred, alpha=0.7, edgecolors='w')
    ax.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], linestyle='--', color='white', linewidth=1)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title("Truth vs Prediction (Scatter)")
    return style_matplotlib_dark(fig)

def plot_line_truth_pred(y_true, y_pred):
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(y_true, label="True", linewidth=2)
    ax.plot(y_pred, label="Predicted", linewidth=2, linestyle="--")
    ax.legend(facecolor="#0E1117", labelcolor="white")
    ax.set_title("Truth vs Prediction (Line)")
    ax.set_xlabel("Index")
    ax.set_ylabel("Value")
    return style_matplotlib_dark(fig)

def plot_residual(y_true, y_pred):
    res = y_true - y_pred
    fig, ax = plt.subplots(figsize=(6,3))
    ax.scatter(y_pred, res, alpha=0.7, edgecolors='w')
    ax.axhline(0, color='white', linestyle='--', linewidth=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residual Plot")
    return style_matplotlib_dark(fig)

def plot_pie_interpretability(labels, values):
    """
    Use plotly for a nice dark pie chart.
    labels: list[str], values: list[float] (percent)
    """
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.35,
                                 marker=dict(line=dict(color='#0E1117', width=2)))])
    fig.update_layout(
        paper_bgcolor='#0E1117',
        plot_bgcolor='#0E1117',
        font_color='white',
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="v", x=1.05, y=0.5, font=dict(color='white'))
    )
    return fig
