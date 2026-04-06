import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(1, 1, figsize=(11, 14))
ax.set_xlim(0, 11)
ax.set_ylim(0, 14)
ax.axis('off')

ax.text(5.5, 13.5, 'Fig. 4: Methodology Flowchart', ha='center', va='center',
        fontsize=16, fontweight='bold', color='#1a1a2e')

def draw_rect(x, y, w, h, text, color, fontsize=10):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.12",
                         facecolor=color, edgecolor='#333', linewidth=1.5)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color='white', multialignment='center')

def draw_oval(x, y, w, h, text, color):
    ellipse = plt.matplotlib.patches.Ellipse((x, y), w, h,
                                               facecolor=color, edgecolor='#333', linewidth=2)
    ax.add_patch(ellipse)
    ax.text(x, y, text, ha='center', va='center', fontsize=11,
            fontweight='bold', color='white')

def draw_arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2.2))

blue = '#1565C0'
teal = '#00897B'
green = '#2E7D32'
orange = '#E65100'
indigo = '#3949AB'
purple = '#6A1B9A'
dark = '#1a1a2e'

cx = 5.5
bw = 7  # box width

# START
draw_oval(cx, 12.8, 2.5, 0.55, 'START', dark)
draw_arrow(cx, 12.52, cx, 11.95)

# Step 1: Data Collection
draw_rect(cx, 11.55, bw, 0.7, 'Data Collection\n(NASA Global Landslide Catalog → Regional Filtering)', blue)
draw_arrow(cx, 11.2, cx, 10.55)

# Step 2: Dataset Preparation
draw_rect(cx, 10.15, bw, 0.7, 'Dataset Preparation\n(30 Landslide + 206 Non-Landslide = 236 samples)', teal)
draw_arrow(cx, 9.8, cx, 9.15)

# Step 3: Terrain Feature Extraction
draw_rect(cx, 8.75, bw, 0.7, 'Terrain Feature Extraction from SRTM DEM\n(Elevation, Slope, Aspect, Curvature)', green)
draw_arrow(cx, 8.4, cx, 7.75)

# Step 4: Preprocessing
draw_rect(cx, 7.35, bw, 0.7, 'Preprocessing & Class Imbalance Handling\n(Data Cleaning + scale_pos_weight)', orange)
draw_arrow(cx, 7.0, cx, 6.35)

# Step 5: Model Training
draw_rect(cx, 5.95, bw, 0.7, 'XGBoost Model Training\n(Stratified 80:20 Split + Hyperparameter Tuning)', indigo)
draw_arrow(cx, 5.6, cx, 4.95)

# Step 6: Validation
draw_rect(cx, 4.55, bw, 0.7, 'Model Validation\n(5-Fold Cross-Validation + ROC-AUC Evaluation)', purple)
draw_arrow(cx, 4.2, cx, 3.55)

# Step 7: Map Generation
draw_rect(cx, 3.15, bw, 0.7, 'Susceptibility Map Generation\n(Grid Prediction → 5 Risk Zones → GeoTIFF Export)', green)
draw_arrow(cx, 2.8, cx, 2.15)

# Step 8: Visualization
draw_rect(cx, 1.75, bw, 0.7, 'Visualization & Results\n(Heatmap, Classified Map, Feature Importance)', blue)
draw_arrow(cx, 1.4, cx, 0.85)

# END
draw_oval(cx, 0.6, 2.5, 0.55, 'END', dark)

plt.tight_layout()
plt.savefig(r'c:\Users\desha\Desktop\mlproj\fig4_flowchart.png', dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("Simplified flowchart saved!")
