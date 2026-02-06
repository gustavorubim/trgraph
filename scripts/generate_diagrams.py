"""Generate publication-quality architecture and pipeline diagrams."""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / 'docs' / 'figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_INPUT = '#4A90D9'
C_GRAPH = '#5CB85C'
C_EMBED = '#F0AD4E'
C_CLASS = '#D9534F'
C_PROC  = '#7E57C2'
C_SPLIT = '#26A69A'
C_TRAIN = '#42A5F5'
C_EVAL  = '#EF5350'
C_ARROW = '#333333'


def _box(ax, x, y, w, h, text, color, fontsize=9, text_color='white', radius=0.15):
    bb = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f'round,pad=0.02,rounding_size={radius}',
        facecolor=color, edgecolor='black', linewidth=1.2, zorder=3)
    ax.add_patch(bb)
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=text_color, zorder=4, wrap=True)
    return bb


def _arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.5, style='->'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw), zorder=2)


def _arrow_curved(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.5, cs='arc3,rad=0.2'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle=cs), zorder=2)


def fig_model_architectures():
    fig, axes = plt.subplots(1, 4, figsize=(14, 7))
    fig.patch.set_facecolor('white')
    fig.suptitle('Model Architectures Comparison', fontsize=15, fontweight='bold', y=0.97)

    bw, bh = 1.6, 0.42
    gap = 0.58

    models = [
        ('MLP\n(Baseline)', [
            ('Input Features\n(165 / 17 dim)', C_INPUT),
            ('Linear + ReLU\n+ Dropout', C_GRAPH),
            ('Linear + ReLU\n+ Dropout', C_GRAPH),
            ('Linear Classifier\n(2 classes)', C_CLASS),
        ]),
        ('GraphSAGE', [
            ('Input Features', C_INPUT),
            ('SAGEConv\n(mean aggr) + ReLU', C_GRAPH),
            ('SAGEConv\n(mean aggr) + ReLU', C_GRAPH),
            ('Linear Classifier\n(2 classes)', C_CLASS),
        ]),
        ('R-GCN', [
            ('Input Features', C_INPUT),
            ('RGCNConv\n(per-relation W)', C_GRAPH),
            ('RGCNConv\n(per-relation W)', C_GRAPH),
            ('Linear Classifier\n(2 classes)', C_CLASS),
        ]),
        ('TR-GNN\n(Ours)', [
            ('Input Features', C_INPUT),
            ('Edge-Type Emb.', C_EMBED),
            ('Edge-Time Emb.', C_EMBED),
            ('TR-GNN Layer\n(msg+aggr+update)', C_GRAPH),
            ('TR-GNN Layer\n(msg+aggr+update)', C_GRAPH),
            ('Linear Classifier\n(2 classes)', C_CLASS),
        ]),
    ]

    annotations = [
        '',
        '+ Neighbourhood\naggregation',
        '+ Per-relation\nweight matrices',
        '+ Temporal &\nrelational embeddings',
    ]

    for idx, (title, layers) in enumerate(models):
        ax = axes[idx]
        ax.set_xlim(-1.5, 1.5)
        n = len(layers)
        top = (n - 1) * gap / 2
        ax.set_ylim(-top - 0.6, top + 0.8)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=12)

        positions = []
        for i, (label, color) in enumerate(layers):
            y = top - i * gap
            _box(ax, 0, y, bw, bh, label, color, fontsize=8)
            positions.append(y)

        for i in range(len(positions) - 1):
            _arrow(ax, 0, positions[i] - bh / 2, 0, positions[i + 1] + bh / 2)

        if annotations[idx]:
            ax.text(0, -top - 0.48, annotations[idx],
                    ha='center', va='center', fontsize=7.5, fontstyle='italic', color='#555')

    handles = [
        mpatches.Patch(facecolor=C_INPUT, edgecolor='black', label='Input'),
        mpatches.Patch(facecolor=C_GRAPH, edgecolor='black', label='Conv / Hidden'),
        mpatches.Patch(facecolor=C_EMBED, edgecolor='black', label='Embedding'),
        mpatches.Patch(facecolor=C_CLASS, edgecolor='black', label='Classifier'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=10,
               frameon=True, edgecolor='#CCC', fancybox=True)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    path = OUT_DIR / 'model_architectures.png'
    fig.savefig(str(path), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved {path}')


def fig_trgnn_detail():
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.patch.set_facecolor('white')
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 9)
    ax.axis('off')
    ax.set_title('TR-GNN: Detailed Architecture', fontsize=14, fontweight='bold', pad=14)

    bw, bh = 2.2, 0.6
    bw_sm, bh_sm = 1.8, 0.55

    _box(ax, 1.5, 8.0, bw, bh, 'Node Features  x_i', C_INPUT, fontsize=9)
    _box(ax, 1.5, 7.0, bw, bh, 'Neighbor Features  x_j', C_INPUT, fontsize=9)
    _box(ax, 5.0, 8.0, bw_sm, bh_sm, 'Edge-Type\nEmbedding', C_EMBED, fontsize=9)
    _box(ax, 8.0, 8.0, bw_sm, bh_sm, 'Edge-Time\nEmbedding', C_EMBED, fontsize=9)

    ax.text(5.0, 7.35, 'e_rel = Emb(edge_type)', ha='center', fontsize=7,
            fontstyle='italic', color='#666')
    ax.text(8.0, 7.35, 'e_time = Emb(bin(ts))', ha='center', fontsize=7,
            fontstyle='italic', color='#666')

    _box(ax, 5.0, 6.2, 2.8, bh_sm, 'Concatenate\n[h_j || e_rel || e_time]', C_PROC, fontsize=9)
    _arrow(ax, 1.5, 7.0 - bh / 2, 5.0 - 1.0, 6.2 + bh_sm / 2, lw=1.3)
    _arrow(ax, 5.0, 8.0 - bh_sm / 2, 5.0, 6.2 + bh_sm / 2, lw=1.3)
    _arrow(ax, 8.0, 8.0 - bh_sm / 2, 5.0 + 1.0, 6.2 + bh_sm / 2, lw=1.3)

    _box(ax, 5.0, 5.1, 2.4, bh_sm, 'Message MLP\n(Linear->ReLU->Linear)', C_GRAPH, fontsize=9)
    _arrow(ax, 5.0, 6.2 - bh_sm / 2, 5.0, 5.1 + bh_sm / 2, lw=1.3)

    _box(ax, 5.0, 4.0, 2.4, bh_sm, 'Mean Aggregation\nsum m_ij / |N(i)|', C_GRAPH, fontsize=9)
    _arrow(ax, 5.0, 5.1 - bh_sm / 2, 5.0, 4.0 + bh_sm / 2, lw=1.3)

    _box(ax, 5.0, 2.8, 2.6, bh_sm, 'Update MLP\n(Linear->ReLU->Linear)', C_GRAPH, fontsize=9)
    _arrow(ax, 5.0, 4.0 - bh_sm / 2, 5.0, 2.8 + bh_sm / 2, lw=1.3)

    _arrow(ax, 1.5, 8.0 - bh / 2, 1.5, 2.2, lw=1.2, color='#888')
    _arrow(ax, 1.5, 2.2, 5.0 - 1.3, 2.2, lw=1.2, color='#888')
    ax.text(0.6, 5.0, 'Residual\nConnection', ha='center', fontsize=7.5,
            fontstyle='italic', color='#888', rotation=90)

    add_label = "Add  (h" + chr(39) + " + x_i)"
    _box(ax, 5.0, 1.8, 2.2, 0.45, add_label, '#78909C', fontsize=9)
    _arrow(ax, 5.0, 2.8 - bh_sm / 2, 5.0, 1.8 + 0.45 / 2, lw=1.3)

    _box(ax, 5.0, 0.9, 2.0, 0.45, 'LayerNorm', '#78909C', fontsize=9)
    _arrow(ax, 5.0, 1.8 - 0.45 / 2, 5.0, 0.9 + 0.45 / 2, lw=1.3)

    _box(ax, 5.0, 0.0, 2.0, 0.5, 'Linear Classifier\n(2 classes)', C_CLASS, fontsize=9)
    _arrow(ax, 5.0, 0.9 - 0.45 / 2, 5.0, 0.0 + 0.5 / 2, lw=1.3)

    ax.annotate('x L layers', xy=(7.8, 3.4), fontsize=10, fontweight='bold',
                fontstyle='italic', color='#444',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF9C4', edgecolor='#999', lw=1))
    ax.plot([7.3, 7.3], [2.5, 5.4], color='#999', lw=1.5, linestyle='--')
    ax.plot([7.3, 7.5], [5.4, 5.4], color='#999', lw=1.5)
    ax.plot([7.3, 7.5], [2.5, 2.5], color='#999', lw=1.5)

    handles = [
        mpatches.Patch(facecolor=C_INPUT, edgecolor='black', label='Input'),
        mpatches.Patch(facecolor=C_EMBED, edgecolor='black', label='Embedding'),
        mpatches.Patch(facecolor=C_PROC, edgecolor='black', label='Concat / Processing'),
        mpatches.Patch(facecolor=C_GRAPH, edgecolor='black', label='Learnable Layers'),
        mpatches.Patch(facecolor=C_CLASS, edgecolor='black', label='Classifier'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=9, frameon=True,
              edgecolor='#CCC', fancybox=True)
    fig.tight_layout()
    path = OUT_DIR / 'trgnn_detail.png'
    fig.savefig(str(path), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved {path}')


def fig_training_pipeline():
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('white')
    ax.set_xlim(-0.5, 13.5)
    ax.set_ylim(-1.5, 3.5)
    ax.axis('off')
    ax.set_title('Training Pipeline', fontsize=14, fontweight='bold', pad=14)

    bw, bh = 1.35, 0.9
    y_main = 1.5
    x_positions = [0.7, 2.3, 3.9, 5.5, 7.1, 8.7, 10.3, 11.9]

    steps = [
        ('Dataset\nLoading', C_INPUT),
        ('Preprocessing\nNaN, labels,\ntimestamp bin', C_PROC),
        ('Split\ntemporal /\nstratified', C_SPLIT),
        ('NeighborLoader\nfanout [15,10]\nmini-batch', C_SPLIT),
        ('Forward\nPass', C_TRAIN),
        ('Loss\nWeighted CE\nclass weights', C_TRAIN),
        ('Backprop\n+ Optimizer\n(Adam)', C_TRAIN),
        ('Early Stopping\npatience=20\nmonitor val AP', C_EVAL),
    ]

    for i, (label, color) in enumerate(steps):
        x = x_positions[i]
        _box(ax, x, y_main, bw, bh, label, color, fontsize=7.5)
        if i > 0:
            _arrow(ax, x_positions[i - 1] + bw / 2, y_main, x - bw / 2, y_main, lw=1.5)

    _arrow_curved(ax, 11.9, y_main - bh / 2, 7.1, y_main - bh / 2,
                  color='#D32F2F', lw=1.5, cs='arc3,rad=-0.35')
    ax.text(9.5, 0.2, 'if not converged', fontsize=7.5, fontstyle='italic',
            ha='center', color='#D32F2F')

    x_post = [9.5, 11.5]
    y_post = -0.6
    post_steps = [
        ('Threshold\nTuning', C_PROC),
        ('Evaluation\nAUROC, AP,\nF1, R@100/R@1000', C_EVAL),
    ]
    _arrow(ax, 11.9, y_main - bh / 2, 9.5, y_post + bh / 2, lw=1.5, color='#666')
    ax.text(11.1, 0.55, 'converged', fontsize=7.5, fontstyle='italic',
            ha='center', color='#666')

    for i, (label, color) in enumerate(post_steps):
        _box(ax, x_post[i], y_post, bw, bh, label, color, fontsize=8)
        if i > 0:
            _arrow(ax, x_post[i - 1] + bw / 2, y_post, x_post[i] - bw / 2, y_post, lw=1.5)

    ax.text(0.7, y_main + bh / 2 + 0.25, 'Elliptic++ / DGraphFin',
            ha='center', fontsize=7.5, fontstyle='italic', color='#555')

    handles = [
        mpatches.Patch(facecolor=C_INPUT, edgecolor='black', label='Data Loading'),
        mpatches.Patch(facecolor=C_PROC, edgecolor='black', label='Processing'),
        mpatches.Patch(facecolor=C_SPLIT, edgecolor='black', label='Splitting / Sampling'),
        mpatches.Patch(facecolor=C_TRAIN, edgecolor='black', label='Training'),
        mpatches.Patch(facecolor=C_EVAL, edgecolor='black', label='Evaluation'),
    ]
    ax.legend(handles=handles, loc='upper left', fontsize=8, frameon=True,
              edgecolor='#CCC', fancybox=True)
    fig.tight_layout()
    path = OUT_DIR / 'training_pipeline.png'
    fig.savefig(str(path), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved {path}')


def fig_ablation_design():
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor('white')
    ax.set_xlim(-1, 13)
    ax.set_ylim(-0.5, 8.5)
    ax.axis('off')
    ax.set_title('Ablation Study Design - 9 Variants', fontsize=14, fontweight='bold', pad=14)

    _box(ax, 6, 7.8, 2.8, 0.6, 'TR-GNN\nAblation Study', '#37474F', fontsize=10)

    group_x = [2.0, 6.0, 10.0]
    group_y = 6.2
    groups = [
        ('Component\nAblations', '#1565C0'),
        ('Architecture\nAblations', '#2E7D32'),
        ('Sampling\nAblations', '#BF360C'),
    ]
    for i, (label, color) in enumerate(groups):
        _box(ax, group_x[i], group_y, 2.4, 0.55, label, color, fontsize=9)
        _arrow(ax, 6, 7.8 - 0.3, group_x[i], group_y + 0.55 / 2, lw=1.5)

    bw_v, bh_v = 2.2, 0.8

    comp = [
        ('full\n(all components)', '#42A5F5'),
        ('no_time\n(remove time emb.)', '#42A5F5'),
        ('no_relation\n(remove rel. emb.)', '#42A5F5'),
        ('no_both\n(remove time + rel.)', '#42A5F5'),
    ]
    for j, (label, color) in enumerate(comp):
        y = 4.8 - j * 1.15
        _box(ax, 2.0, y, bw_v, bh_v, label, color, fontsize=8)
        if j == 0:
            _arrow(ax, 2.0, group_y - 0.55 / 2, 2.0, y + bh_v / 2, lw=1.3)
        else:
            _arrow(ax, 2.0, y + 1.15 - bh_v / 2, 2.0, y + bh_v / 2, lw=1.0, color='#888')

    arch = [
        ('depth_1\n(1 TR-GNN layer)', '#66BB6A'),
        ('depth_2\n(2 TR-GNN layers)', '#66BB6A'),
        ('depth_3\n(3 TR-GNN layers)', '#66BB6A'),
    ]
    for j, (label, color) in enumerate(arch):
        y = 4.8 - j * 1.15
        _box(ax, 6.0, y, bw_v, bh_v, label, color, fontsize=8)
        if j == 0:
            _arrow(ax, 6.0, group_y - 0.55 / 2, 6.0, y + bh_v / 2, lw=1.3)
        else:
            _arrow(ax, 6.0, y + 1.15 - bh_v / 2, 6.0, y + bh_v / 2, lw=1.0, color='#888')

    samp = [
        ('fanout_small\n[5, 5]', '#FF7043'),
        ('fanout_medium\n[15, 10]', '#FF7043'),
        ('fanout_large\n[25, 15]', '#FF7043'),
    ]
    for j, (label, color) in enumerate(samp):
        y = 4.8 - j * 1.15
        _box(ax, 10.0, y, bw_v, bh_v, label, color, fontsize=8)
        if j == 0:
            _arrow(ax, 10.0, group_y - 0.55 / 2, 10.0, y + bh_v / 2, lw=1.3)
        else:
            _arrow(ax, 10.0, y + 1.15 - bh_v / 2, 10.0, y + bh_v / 2, lw=1.0, color='#888')

    highlights = [(2.0, 4.8), (6.0, 3.65), (10.0, 3.65)]
    for (hx, hy) in highlights:
        rect = FancyBboxPatch(
            (hx - bw_v / 2 - 0.08, hy - bh_v / 2 - 0.08),
            bw_v + 0.16, bh_v + 0.16,
            boxstyle='round,pad=0.02,rounding_size=0.18',
            facecolor='none', edgecolor='#FFD600', linewidth=2.5,
            linestyle='--', zorder=5)
        ax.add_patch(rect)

    ax.text(6.0, 0.2, 'Yellow dashed border = default configuration',
            ha='center', fontsize=9, fontstyle='italic', color='#888')
    ax.text(6.0, -0.3,
            'Total: 4+3+3=10 configs (full+depth_2+fanout_medium overlap -> 9 unique)',
            ha='center', fontsize=8.5, color='#555')

    fig.tight_layout()
    path = OUT_DIR / 'ablation_design.png'
    fig.savefig(str(path), dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved {path}')


if __name__ == '__main__':
    print('Generating diagrams ...')
    fig_model_architectures()
    fig_trgnn_detail()
    fig_training_pipeline()
    fig_ablation_design()
    print('Done - all figures saved to', OUT_DIR)
