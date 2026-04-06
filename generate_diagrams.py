import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ============================================================
# FIGURE 1: Data Collection & Terrain Feature Extraction
# ============================================================
def draw_fig1():
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    
    # Title
    ax.text(8, 8.5, 'Fig. 1: Data Collection and Terrain Feature Extraction Pipeline',
            ha='center', va='center', fontsize=16, fontweight='bold', color='#1a1a2e')
    
    # Colors
    c1 = '#2196F3'  # blue
    c2 = '#1565C0'  # dark blue
    c3 = '#4CAF50'  # green
    c4 = '#FF9800'  # orange
    c5 = '#9C27B0'  # purple
    white = 'white'
    
    def draw_box(x, y, w, h, text, color, fontsize=9, textcolor='white'):
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.15", 
                             facecolor=color, edgecolor='#333', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                fontweight='bold', color=textcolor, wrap=True,
                multialignment='center')
    
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    
    # Row 1: NASA Catalog
    draw_box(2.5, 7, 3.5, 1, 'NASA Global\nLandslide Catalog\n(11,033 records)', c2)
    
    # Arrow down
    draw_arrow(2.5, 6.5, 2.5, 5.8)
    
    # Row 2: Regional Filtering
    draw_box(2.5, 5.2, 3.5, 1, 'Regional Filtering\nLat: 21–24°N\nLon: 88–92°E', c1)
    
    # Split arrows
    draw_arrow(2.5, 4.7, 1.5, 4.0)
    draw_arrow(2.5, 4.7, 3.5, 4.0)
    
    # Row 3: Split into landslide / non-landslide
    draw_box(1.5, 3.4, 2.5, 0.9, 'Landslide Points\n(30 samples)', '#E53935')
    draw_box(3.8, 3.4, 2.8, 0.9, 'Random Non-Landslide\nGeneration (206 samples)', '#FF7043')
    
    # Merge arrows
    draw_arrow(1.5, 2.95, 2.5, 2.3)
    draw_arrow(3.8, 2.95, 2.5, 2.3)
    
    # Row 4: Combined dataset
    draw_box(2.5, 1.8, 3.5, 0.9, 'Combined Binary Dataset\n(236 samples, target: 0/1)', c5)
    
    # === RIGHT SIDE: DEM Pipeline ===
    
    # SRTM DEM
    draw_box(10, 7, 3.5, 1, 'SRTM DEM Tiles\n(10 tiles, 1-arc-second\n~30m resolution)', c2)
    
    draw_arrow(10, 6.5, 10, 5.8)
    
    # Terrain computation
    draw_box(10, 5.2, 3.5, 1, 'Terrain Feature\nComputation\n(numpy gradients)', c1)
    
    draw_arrow(10, 4.7, 10, 4.0)
    
    # 4 features
    draw_box(8.5, 3.4, 1.8, 0.9, 'Elevation\n(meters)', c3)
    draw_box(10, 3.4, 1.5, 0.9, 'Slope\n(degrees)', c3)
    draw_box(11.5, 3.4, 1.5, 0.9, 'Aspect\n(degrees)', c3)
    draw_box(13.2, 3.4, 1.8, 0.9, 'Curvature\n(Laplacian)', c3)
    
    # Merge all features
    draw_arrow(8.5, 2.95, 10, 2.3)
    draw_arrow(10, 2.95, 10, 2.3)
    draw_arrow(11.5, 2.95, 10, 2.3)
    draw_arrow(13.2, 2.95, 10, 2.3)
    
    draw_box(10, 1.8, 3.5, 0.9, 'Terrain Features\nfor Each Sample Point', c5)
    
    # === BOTTOM: Final merge ===
    draw_arrow(2.5, 1.35, 6.5, 0.7)
    draw_arrow(10, 1.35, 6.5, 0.7)
    
    draw_box(6.5, 0.5, 5, 0.8, 'Final Dataset (236 × 7): lat, lon, elevation, slope, aspect, curvature, target', '#1a1a2e', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(r'c:\Users\desha\Desktop\mlproj\fig1_data_pipeline.png', dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Fig 1 saved!")


# ============================================================
# FIGURE 2: XGBoost Model Training & Optimization
# ============================================================
def draw_fig2():
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    ax.text(7, 11.5, 'Fig. 2: XGBoost Model Training and Optimization Pipeline',
            ha='center', va='center', fontsize=16, fontweight='bold', color='#1a1a2e')
    
    c1 = '#00897B'  # teal
    c2 = '#00695C'  # dark teal
    c3 = '#4DB6AC'  # light teal
    c4 = '#FF7043'  # orange
    c5 = '#5C6BC0'  # indigo
    
    def draw_box(x, y, w, h, text, color, fontsize=10, textcolor='white'):
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.15",
                             facecolor=color, edgecolor='#333', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                fontweight='bold', color=textcolor, multialignment='center')
    
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    
    # Step 1: Dataset
    draw_box(7, 10.7, 5, 0.8, 'Prepared Dataset (236 samples, 7 features)', c2)
    draw_arrow(7, 10.3, 7, 9.7)
    
    # Step 2: Train-test split
    draw_box(7, 9.3, 5, 0.8, 'Stratified Train-Test Split (80 : 20)', c1)
    
    # Split arrows
    draw_arrow(5.5, 8.9, 4, 8.3)
    draw_arrow(8.5, 8.9, 10.5, 8.3)
    
    # Training set / Test set
    draw_box(4, 7.9, 3, 0.7, 'Training Set (189 samples)', c5)
    draw_box(10.5, 7.9, 3, 0.7, 'Test Set (47 samples)', c4)
    
    draw_arrow(4, 7.55, 4, 6.9)
    
    # Class imbalance
    draw_box(4, 6.5, 3.5, 0.7, 'Class Imbalance Handling\n(scale_pos_weight = neg/pos)', '#E53935')
    draw_arrow(4, 6.15, 4, 5.5)
    
    # Baseline model
    draw_box(4, 5.1, 4.5, 0.8, 'Baseline XGBoost Classifier\nn_estimators=150, max_depth=4\nlearning_rate=0.05, subsample=0.8', c2,
             fontsize=9)
    draw_arrow(4, 4.7, 4, 4.0)
    
    # Hyperparameter tuning
    draw_box(4, 3.5, 4.5, 0.9, 'RandomizedSearchCV\nHyperparameter Tuning\n(10 iterations, 5-fold CV, ROC-AUC)', c1)
    draw_arrow(4, 3.05, 4, 2.4)
    
    # Cross validation
    draw_box(4, 2.0, 4.5, 0.7, 'Stratified 5-Fold Cross-Validation', c5)
    draw_arrow(4, 1.65, 4, 1.0)
    
    # Optimized model
    draw_box(4, 0.6, 3.5, 0.7, 'Optimized XGBoost Model\n(Best Parameters)', '#1a1a2e')
    
    # Test evaluation path
    draw_arrow(10.5, 7.55, 10.5, 4.0)
    draw_arrow(6.3, 0.6, 8.5, 0.6)
    
    draw_box(10.5, 3.5, 3.5, 1.5, 'Model Evaluation\n─────────────\nAccuracy\nROC-AUC\nConfusion Matrix\nPrecision-Recall\nF1-Score', c4, fontsize=9)
    
    # Arrow from optimized to evaluation
    draw_arrow(10.5, 2.75, 10.5, 1.2)
    
    draw_box(10.5, 0.6, 3.5, 0.8, 'Feature Importance\nAnalysis', c2)
    
    plt.tight_layout()
    plt.savefig(r'c:\Users\desha\Desktop\mlproj\fig2_model_pipeline.png', dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Fig 2 saved!")


# ============================================================
# FIGURE 3: Susceptibility Map Generation & Visualization
# ============================================================
def draw_fig3():
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    
    ax.text(8, 8.5, 'Fig. 3: Susceptibility Map Generation and Visualization Pipeline',
            ha='center', va='center', fontsize=16, fontweight='bold', color='#1a1a2e')
    
    c1 = '#E65100'  # deep orange
    c2 = '#F57C00'  # orange
    c3 = '#FFB74D'  # light orange
    c4 = '#5C6BC0'  # indigo
    c5 = '#2E7D32'  # green
    
    def draw_box(x, y, w, h, text, color, fontsize=10, textcolor='white'):
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.15",
                             facecolor=color, edgecolor='#333', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                fontweight='bold', color=textcolor, multialignment='center')
    
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    
    # Row 1
    draw_box(3, 7.2, 3.5, 0.9, 'Study Region Grid\n120 × 160 = 19,200 points', c1)
    draw_box(10, 7.2, 3.5, 0.9, 'SRTM DEM Tiles\n(10 tiles)', c4)
    
    draw_arrow(3, 6.75, 3, 6.1)
    draw_arrow(10, 6.75, 7, 6.1)
    
    # Row 2: Feature extraction for grid
    draw_box(6.5, 5.7, 5, 0.8, 'Extract Terrain Features for Each Grid Point\n(elevation, slope, aspect, curvature)', c2)
    draw_arrow(6.5, 5.3, 6.5, 4.6)
    
    # Row 3: Trained model
    draw_box(6.5, 4.2, 4, 0.8, 'Trained XGBoost Model\n(Optimized)', '#1a1a2e')
    draw_arrow(6.5, 3.8, 6.5, 3.1)
    
    # Row 4: Probability prediction
    draw_box(6.5, 2.7, 4.5, 0.8, 'Landslide Probability\nPrediction (0.0 – 1.0)', c2)
    
    # Split
    draw_arrow(4.5, 2.3, 3, 1.6)
    draw_arrow(8.5, 2.3, 11, 1.6)
    
    # Row 5: Classification and GeoTIFF
    draw_box(3, 1.0, 4.5, 1.0, 'Susceptibility Classification\n─────────────────\nVery Low  (< 0.2)\nLow        (0.2 – 0.4)\nModerate (0.4 – 0.6)\nHigh        (0.6 – 0.8)\nVery High (≥ 0.8)', c5, fontsize=8)
    
    draw_box(11, 1.2, 3.5, 0.7, 'GeoTIFF Export\n(EPSG:4326, WGS84)', c4)
    
    # Outputs
    draw_box(8, 0.3, 2.5, 0.5, 'Heatmap', c1, fontsize=9)
    draw_box(11, 0.3, 2.5, 0.5, 'Risk Map', c1, fontsize=9)
    draw_box(14, 0.3, 2.5, 0.5, 'Feature Plot', c1, fontsize=9)
    
    draw_arrow(11, 0.85, 8, 0.55)
    draw_arrow(11, 0.85, 11, 0.55)
    draw_arrow(11, 0.85, 14, 0.55)
    
    plt.tight_layout()
    plt.savefig(r'c:\Users\desha\Desktop\mlproj\fig3_map_pipeline.png', dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Fig 3 saved!")


# ============================================================
# FIGURE 4: Complete Methodology Flowchart
# ============================================================
def draw_fig4():
    fig, ax = plt.subplots(1, 1, figsize=(12, 18))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 18)
    ax.axis('off')
    
    ax.text(6, 17.5, 'Fig. 4: Complete Methodology Flowchart',
            ha='center', va='center', fontsize=16, fontweight='bold', color='#1a1a2e')
    
    def draw_rect(x, y, w, h, text, color, fontsize=10):
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle="round,pad=0.12",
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
    
    def draw_diamond(x, y, w, h, text, color, fontsize=9):
        diamond = plt.Polygon([(x, y+h/2), (x+w/2, y), (x, y-h/2), (x-w/2, y)],
                              facecolor=color, edgecolor='#333', linewidth=1.5)
        ax.add_patch(diamond)
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                fontweight='bold', color='white', multialignment='center')
    
    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    
    # Colors
    blue = '#1565C0'
    teal = '#00897B'
    green = '#2E7D32'
    orange = '#E65100'
    red = '#C62828'
    indigo = '#3949AB'
    purple = '#6A1B9A'
    dark = '#1a1a2e'
    
    cx = 6  # center x
    steps_y = [16.8, 15.8, 14.8, 13.8, 12.8, 11.8, 10.8, 9.8, 8.8, 7.6, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5]
    
    # START
    draw_oval(cx, steps_y[0], 2.5, 0.6, 'START', dark)
    draw_arrow(cx, steps_y[0]-0.3, cx, steps_y[1]+0.35)
    
    # Step 1
    draw_rect(cx, steps_y[1], 6, 0.6, 'Load NASA Global Landslide Catalog (11,033 records)', blue)
    draw_arrow(cx, steps_y[1]-0.3, cx, steps_y[2]+0.35)
    
    # Step 2
    draw_rect(cx, steps_y[2], 6, 0.6, 'Filter Regional Subset: Lat 21–24°N, Lon 88–92°E', blue)
    draw_arrow(cx, steps_y[2]-0.3, cx, steps_y[3]+0.35)
    
    # Step 3
    draw_rect(cx, steps_y[3], 6, 0.6, 'Extract 30 Landslide + Generate 206 Non-Landslide Points', teal)
    draw_arrow(cx, steps_y[3]-0.3, cx, steps_y[4]+0.35)
    
    # Step 4
    draw_rect(cx, steps_y[4], 6, 0.6, 'Combine into Binary Dataset (236 samples, target: 0/1)', teal)
    draw_arrow(cx, steps_y[4]-0.3, cx, steps_y[5]+0.35)
    
    # Step 5
    draw_rect(cx, steps_y[5], 6, 0.6, 'Load SRTM DEM Tiles (10 tiles, ~30m resolution)', green)
    draw_arrow(cx, steps_y[5]-0.3, cx, steps_y[6]+0.35)
    
    # Step 6
    draw_rect(cx, steps_y[6], 6, 0.6, 'Compute Terrain Features: Elevation, Slope, Aspect, Curvature', green)
    draw_arrow(cx, steps_y[6]-0.3, cx, steps_y[7]+0.35)
    
    # Step 7
    draw_rect(cx, steps_y[7], 6, 0.6, 'Data Cleaning: Remove Rows with Missing Values', orange)
    draw_arrow(cx, steps_y[7]-0.3, cx, steps_y[8]+0.35)
    
    # Diamond: Class Imbalance
    draw_diamond(cx, steps_y[8], 4, 0.8, 'Class\nImbalanced?', red)
    ax.text(cx + 2.3, steps_y[8] + 0.1, 'Yes', fontsize=10, fontweight='bold', color=red)
    draw_arrow(cx, steps_y[8]-0.4, cx, steps_y[9]+0.35)
    
    # Step 8
    draw_rect(cx, steps_y[9], 6, 0.6, 'Apply scale_pos_weight (ratio: neg/pos samples)', red)
    draw_arrow(cx, steps_y[9]-0.3, cx, steps_y[10]+0.35)
    
    # Step 9
    draw_rect(cx, steps_y[10], 6, 0.6, 'Stratified Train-Test Split (80% Train, 20% Test)', indigo)
    draw_arrow(cx, steps_y[10]-0.3, cx, steps_y[11]+0.35)
    
    # Step 10
    draw_rect(cx, steps_y[11], 6, 0.6, 'Train Baseline XGBoost Classifier', indigo)
    draw_arrow(cx, steps_y[11]-0.3, cx, steps_y[12]+0.35)
    
    # Step 11
    draw_rect(cx, steps_y[12], 6, 0.6, 'RandomizedSearchCV: Hyperparameter Tuning (10 iter)', purple)
    draw_arrow(cx, steps_y[12]-0.3, cx, steps_y[13]+0.35)
    
    # Step 12
    draw_rect(cx, steps_y[13], 6, 0.6, 'Stratified 5-Fold Cross-Validation', purple)
    draw_arrow(cx, steps_y[13]-0.3, cx, steps_y[14]+0.35)
    
    # Step 13
    draw_rect(cx, steps_y[14], 6, 0.6, 'Evaluate: Accuracy, ROC-AUC, Confusion Matrix, PR Curve', orange)
    draw_arrow(cx, steps_y[14]-0.3, cx, steps_y[15]+0.35)
    
    # Step 14
    draw_rect(cx, steps_y[15], 6, 0.6, 'Generate Grid Predictions → Classify 5 Susceptibility Zones', green)
    draw_arrow(cx, steps_y[15]-0.3, cx, steps_y[16]+0.2)
    
    # END
    draw_oval(cx, steps_y[16], 3.5, 0.55, 'Export GeoTIFF + Visualize', dark)
    
    plt.tight_layout()
    plt.savefig(r'c:\Users\desha\Desktop\mlproj\fig4_flowchart.png', dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("Fig 4 saved!")


# Run all
draw_fig1()
draw_fig2()
draw_fig3()
draw_fig4()
print("\nAll 4 figures generated successfully!")
