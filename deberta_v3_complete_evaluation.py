#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeBERTa-v3-base Go-Emotions Evaluation - Complete Code
=======================================================
This notebook evaluates the mrm8488/deberta-v3-base-go-emotions model
on the Go-Emotions dataset test split.

Author: Your Name
Date: February 27, 2026
"""

# ============================================================================
# STEP 1: INSTALL REQUIRED PACKAGES
# ============================================================================
print("Installing required packages...")
import subprocess
import sys

packages = [
    "datasets",
    "transformers",
    "pandas",
    "matplotlib",
    "tqdm",
    "scikit-learn",
    "torch"
]

for package in packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])

print("✓ All packages installed successfully\n")

# ============================================================================
# STEP 2: IMPORT LIBRARIES
# ============================================================================
print("Importing libraries...")

import datasets
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn import metrics
import torch
import warnings
warnings.filterwarnings('ignore')

print("✓ Libraries imported successfully\n")

# ============================================================================
# STEP 3: LOAD THE GO-EMOTIONS DATASET
# ============================================================================
print("="*70)
print("LOADING GO-EMOTIONS DATASET")
print("="*70)

dataset_name = "go_emotions"
dataset_config = "simplified"  # 28 emotion categories (27 emotions + neutral)

print(f"\nDataset: {dataset_name}")
print(f"Config: {dataset_config}")
print("Loading dataset from HuggingFace...")

dataset_dict = datasets.load_dataset(dataset_name, dataset_config)
split_name = "test"

print(f"\n✓ Dataset loaded successfully!")
print(f"  - Train size: {len(dataset_dict['train']):,}")
print(f"  - Test size: {len(dataset_dict[split_name]):,}")

# Display sample data
print(f"\nSample from test set:")
print(f"  Text: {dataset_dict[split_name]['text'][0]}")
print(f"  Labels: {dataset_dict[split_name]['labels'][0]}")

# ============================================================================
# STEP 4: GET LABEL NAMES
# ============================================================================
print("\n" + "="*70)
print("EMOTION LABELS")
print("="*70)

labels = dataset_dict[split_name].features['labels'].feature.names
num_labels = len(labels)

print(f"\nTotal emotion categories: {num_labels}")
print("\nLabel mapping:")
for i, label in enumerate(labels):
    print(f"  {i:2d}: {label}")

# ============================================================================
# STEP 5: BUILD GROUND TRUTH MATRIX
# ============================================================================
print("\n" + "="*70)
print("BUILDING GROUND TRUTH MATRIX")
print("="*70)

num_items = len(dataset_dict[split_name])

# Create a binary matrix: [num_items x num_labels]
# y_targets_all[i, j] = 1 if item i has label j, else 0
y_targets_all = np.zeros((num_items, num_labels), dtype=int)

for i, labels_indices in enumerate(dataset_dict[split_name]['labels']):
    for label_index in labels_indices:
        y_targets_all[i, label_index] = 1

print(f"\nGround truth matrix shape: {y_targets_all.shape}")
print(f"  - Rows (samples): {y_targets_all.shape[0]:,}")
print(f"  - Columns (labels): {y_targets_all.shape[1]}")

# Display statistics
total_labels = y_targets_all.sum()
avg_labels_per_sample = total_labels / num_items
print(f"\nDataset statistics:")
print(f"  - Total label assignments: {total_labels:,}")
print(f"  - Average labels per sample: {avg_labels_per_sample:.2f}")

print("\nSample ground truth (first 3 samples):")
print(y_targets_all[:3])

# ============================================================================
# STEP 6: LOAD DEBERTA-V3 MODEL
# ============================================================================
print("\n" + "="*70)
print("LOADING DEBERTA-V3 MODEL")
print("="*70)

# Model path (adjust if needed)
MODEL_PATH = ".models/mrm8488__deberta-v3-base-goemotions"
# Or use from HuggingFace Hub:
# MODEL_PATH = "mrm8488/deberta-v3-base-go-emotions"

print(f"\nModel path: {MODEL_PATH}")

# Check for GPU
device = 0 if torch.cuda.is_available() else -1
print(f"Device: {'CUDA (GPU)' if device == 0 else 'CPU'}")

# Load model and tokenizer
print("\nLoading model and tokenizer...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Create text classification pipeline
classifier = pipeline(
    task="text-classification",
    model=model,
    tokenizer=tokenizer,
    top_k=None,  # Return all labels with scores
    device=device
)

print("✓ Model loaded successfully!")
print(f"  - Model type: {model.config.model_type}")
print(f"  - Number of labels: {model.config.num_labels}")

# ============================================================================
# STEP 7: CREATE LABEL MAPPING (CRITICAL FOR DEBERTA!)
# ============================================================================
print("\n" + "="*70)
print("CREATING LABEL MAPPING")
print("="*70)

# DeBERTa outputs labels as "LABEL_0", "LABEL_1", etc.
# We need to map these to actual emotion names

# Get the model's id2label mapping from config
id2label = model.config.id2label

print("\nModel's internal label mapping:")
for idx in sorted(id2label.keys())[:5]:
    print(f"  {idx}: {id2label[idx]}")
print("  ...")

# Create reverse mapping: LABEL_X -> emotion_name
label_mapping = {}
for idx, emotion_name in id2label.items():
    label_key = f"LABEL_{idx}"  # DeBERTa format
    label_mapping[label_key] = emotion_name

print(f"\n✓ Label mapping created with {len(label_mapping)} entries")
print("\nSample mappings:")
for k, v in list(label_mapping.items())[:5]:
    print(f"  {k} -> {v}")

# ============================================================================
# STEP 8: RUN INFERENCE ON TEST SET
# ============================================================================
print("\n" + "="*70)
print("RUNNING INFERENCE")
print("="*70)

print(f"\nProcessing {num_items:,} samples...")
print("This may take several minutes depending on your hardware.\n")

# Run inference with progress bar
model_outputs = classifier(
    list(dataset_dict[split_name]['text']),
    batch_size=16  # Adjust based on your GPU memory
)

print("\n✓ Inference complete!")

# Display sample output
print("\nSample model output (first example):")
print(f"Text: '{dataset_dict[split_name]['text'][0]}'")
print("\nTop 5 predictions:")
for pred in model_outputs[0][:5]:
    print(f"  {pred['label']}: {pred['score']:.4f}")

# ============================================================================
# STEP 9: PROCESS MODEL OUTPUTS
# ============================================================================
print("\n" + "="*70)
print("PROCESSING MODEL OUTPUTS")
print("="*70)

# Initialize probability matrix
y_probas_all = np.zeros((num_items, num_labels), dtype=float)

print("\nConverting model outputs to probability matrix...")

for i, item_probas in enumerate(tqdm(model_outputs, desc="Processing")):
    for item_proba in item_probas:
        # Get DeBERTa's label (e.g., "LABEL_18")
        deberta_label = item_proba['label']
        score = item_proba['score']

        # Map LABEL_X to emotion name
        emotion_name = label_mapping.get(deberta_label)

        # Find the index of this emotion in our label list
        if emotion_name and emotion_name in labels:
            label_index = labels.index(emotion_name)
            y_probas_all[i, label_index] = score

print(f"\n✓ Probability matrix created!")
print(f"  Shape: {y_probas_all.shape}")
print(f"  Min probability: {y_probas_all.min():.4f}")
print(f"  Max probability: {y_probas_all.max():.4f}")
print(f"  Mean probability: {y_probas_all.mean():.4f}")

print("\nSample probabilities (first example):")
sample_probs = y_probas_all[0]
top_5_indices = np.argsort(sample_probs)[::-1][:5]
for idx in top_5_indices:
    print(f"  {labels[idx]:15s}: {sample_probs[idx]:.4f}")

# ============================================================================
# STEP 10: DEFINE EVALUATION FUNCTIONS
# ============================================================================
print("\n" + "="*70)
print("DEFINING EVALUATION FUNCTIONS")
print("="*70)

def calc_label_metrics(label, y_targets, y_preds, threshold):
    """Calculate metrics for a single label"""
    return {
        'label': label,
        'accuracy': metrics.accuracy_score(y_targets, y_preds),
        'precision': metrics.precision_score(y_targets, y_preds, zero_division=0),
        'recall': metrics.recall_score(y_targets, y_preds, zero_division=0),
        'f1': metrics.f1_score(y_targets, y_preds, zero_division=0),
        'mcc': metrics.matthews_corrcoef(y_targets, y_preds),
        'support': int(y_targets.sum()),
        'threshold': threshold,
    }

def evaluate_at_threshold(y_targets_all, y_probas_all, labels, threshold=0.5):
    """Evaluate model at a specific threshold"""
    y_preds_all = (y_probas_all >= threshold).astype(int)

    results = []
    for label_index, label in enumerate(labels):
        y_targets = y_targets_all[:, label_index]
        y_preds = y_preds_all[:, label_index]
        results.append(calc_label_metrics(label, y_targets, y_preds, threshold))

    return pd.DataFrame(results, index=labels)

print("✓ Evaluation functions defined")

# ============================================================================
# STEP 11: EVALUATE AT THRESHOLD 0.5
# ============================================================================
print("\n" + "="*70)
print("EVALUATION AT THRESHOLD 0.5")
print("="*70)

threshold = 0.5
y_preds_all = (y_probas_all >= threshold).astype(int)

# Calculate overall metrics
print("\nOVERALL METRICS (Macro Average):")
print("-" * 40)
overall_accuracy = metrics.accuracy_score(y_targets_all, y_preds_all)
overall_precision = metrics.precision_score(y_targets_all, y_preds_all, average='macro', zero_division=0)
overall_recall = metrics.recall_score(y_targets_all, y_preds_all, average='macro', zero_division=0)
overall_f1 = metrics.f1_score(y_targets_all, y_preds_all, average='macro', zero_division=0)

print(f"Accuracy:  {overall_accuracy:.4f}")
print(f"Precision: {overall_precision:.4f}")
print(f"Recall:    {overall_recall:.4f}")
print(f"F1 Score:  {overall_f1:.4f}")

# Calculate per-label metrics
print("\nPER-LABEL METRICS:")
print("-" * 40)

per_label_results = evaluate_at_threshold(y_targets_all, y_probas_all, labels, threshold)

# Display results
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
print(per_label_results.drop(columns=['label']).round(3).to_string())

# Save results to CSV
per_label_results.to_csv('deberta_v3_results_threshold_0.5.csv')
print("\n✓ Results saved to 'deberta_v3_results_threshold_0.5.csv'")

# ============================================================================
# STEP 12: VISUALIZATIONS
# ============================================================================
print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

# 1. F1 Score by Emotion (sorted by support)
fig, ax = plt.subplots(figsize=(12, 6))
sorted_df = per_label_results.sort_values(by='support')
ax.barh(range(len(sorted_df)), sorted_df['f1'], color='steelblue')
ax.set_yticks(range(len(sorted_df)))
ax.set_yticklabels(sorted_df.index)
ax.set_xlabel('F1 Score', fontsize=12)
ax.set_ylabel('Emotion', fontsize=12)
ax.set_title('DeBERTa-v3: F1 Score by Emotion (sorted by support)', fontsize=14, fontweight='bold')
ax.set_xlim(0, 1)
ax.grid(axis='x', alpha=0.3)

# Add support counts
for i, (idx, row) in enumerate(sorted_df.iterrows()):
    ax.text(row['f1'] + 0.02, i, f"(n={row['support']})", 
            va='center', fontsize=8, color='gray')

plt.tight_layout()
plt.savefig('deberta_v3_f1_scores.png', dpi=300, bbox_inches='tight')
print("✓ Chart 1 saved: 'deberta_v3_f1_scores.png'")
plt.show()

# 2. Precision, Recall, F1 comparison
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(labels))
width = 0.25

ax.bar(x - width, per_label_results['precision'], width, label='Precision', color='#2ecc71')
ax.bar(x, per_label_results['recall'], width, label='Recall', color='#3498db')
ax.bar(x + width, per_label_results['f1'], width, label='F1', color='#e74c3c')

ax.set_xlabel('Emotion', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('DeBERTa-v3: Precision, Recall, and F1 Score by Emotion', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.legend()
ax.set_ylim(0, 1)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('deberta_v3_metrics_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Chart 2 saved: 'deberta_v3_metrics_comparison.png'")
plt.show()

# 3. Support distribution
fig, ax = plt.subplots(figsize=(12, 6))
sorted_df = per_label_results.sort_values(by='support', ascending=False)
ax.bar(range(len(sorted_df)), sorted_df['support'], color='coral')
ax.set_xticks(range(len(sorted_df)))
ax.set_xticklabels(sorted_df.index, rotation=45, ha='right')
ax.set_xlabel('Emotion', fontsize=12)
ax.set_ylabel('Number of Samples', fontsize=12)
ax.set_title('DeBERTa-v3: Label Distribution in Test Set', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('deberta_v3_label_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Chart 3 saved: 'deberta_v3_label_distribution.png'")
plt.show()

# ============================================================================
# STEP 13: FIND OPTIMAL THRESHOLDS (OPTIONAL)
# ============================================================================
print("\n" + "="*70)
print("FINDING OPTIMAL THRESHOLDS PER LABEL")
print("="*70)

print("\nSearching for optimal thresholds (this may take a minute)...")

threshold_results = {}
thresholds_to_try = np.arange(0.05, 1.0, 0.05)

for threshold in tqdm(thresholds_to_try, desc="Testing thresholds"):
    threshold_results[threshold] = []
    y_preds_temp = (y_probas_all >= threshold).astype(int)

    for label_index, label in enumerate(labels):
        y_targets = y_targets_all[:, label_index]
        y_preds = y_preds_temp[:, label_index]
        threshold_results[threshold].append(
            calc_label_metrics(label, y_targets, y_preds, threshold)
        )

# Find best threshold per label (maximize F1)
best = {'label': {}, 'f1': {}, 'result': {}}
for label in labels:
    best['label'][label] = label
    best['f1'][label] = -1
    best['result'][label] = None

    for threshold, results in threshold_results.items():
        for result in results:
            if result['label'] == label:
                if result['f1'] > best['f1'][label]:
                    best['f1'][label] = result['f1']
                    best['result'][label] = result

optimal_results = [best['result'][label] for label in labels]
optimal_df = pd.DataFrame(optimal_results, index=labels)

print("\n✓ Optimal thresholds found!")
print("\nOPTIMAL THRESHOLDS PER LABEL:")
print("-" * 70)
print(optimal_df[['threshold', 'precision', 'recall', 'f1', 'support']].round(3).to_string())

# Save optimal results
optimal_df.to_csv('deberta_v3_results_optimal_thresholds.csv')
print("\n✓ Results saved to 'deberta_v3_results_optimal_thresholds.csv'")

# Compare improvements
print("\nCOMPARISON: Fixed Threshold (0.5) vs Optimal Thresholds:")
print("-" * 70)
f1_improvement = (optimal_df['f1'].mean() - per_label_results['f1'].mean()) * 100
precision_improvement = (optimal_df['precision'].mean() - per_label_results['precision'].mean()) * 100
recall_improvement = (optimal_df['recall'].mean() - per_label_results['recall'].mean()) * 100

print(f"Precision: {per_label_results['precision'].mean():.4f} → {optimal_df['precision'].mean():.4f} ({precision_improvement:+.2f}%)")
print(f"Recall:    {per_label_results['recall'].mean():.4f} → {optimal_df['recall'].mean():.4f} ({recall_improvement:+.2f}%)")
print(f"F1 Score:  {per_label_results['f1'].mean():.4f} → {optimal_df['f1'].mean():.4f} ({f1_improvement:+.2f}%)")

# 4. Threshold optimization visualization
fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(optimal_df['threshold'], optimal_df['f1'], 
          s=optimal_df['support']*2, alpha=0.6, c=optimal_df['f1'], 
          cmap='RdYlGn', edgecolors='black', linewidth=0.5)

for idx, row in optimal_df.iterrows():
    if row['support'] > 100:  # Label large clusters
        ax.annotate(idx, (row['threshold'], row['f1']), 
                   fontsize=8, alpha=0.7)

ax.set_xlabel('Optimal Threshold', fontsize=12)
ax.set_ylabel('F1 Score', fontsize=12)
ax.set_title('DeBERTa-v3: Optimal Thresholds vs F1 Score (bubble size = support)', 
            fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
plt.colorbar(ax.collections[0], ax=ax, label='F1 Score')

plt.tight_layout()
plt.savefig('deberta_v3_optimal_thresholds.png', dpi=300, bbox_inches='tight')
print("✓ Chart 4 saved: 'deberta_v3_optimal_thresholds.png'")
plt.show()

# ============================================================================
# STEP 14: CONFUSION MATRIX FOR TOP EMOTION
# ============================================================================
print("\n" + "="*70)
print("CONFUSION MATRIX ANALYSIS")
print("="*70)

# Find emotion with highest support
top_emotion_idx = per_label_results['support'].idxmax()
top_emotion_label_idx = labels.index(top_emotion_idx)

y_true_top = y_targets_all[:, top_emotion_label_idx]
y_pred_top = y_preds_all[:, top_emotion_label_idx]

cm = metrics.confusion_matrix(y_true_top, y_pred_top)

print(f"\nConfusion Matrix for '{top_emotion_idx}' (highest support):")
print(f"  TN: {cm[0,0]:4d}  |  FP: {cm[0,1]:4d}")
print(f"  FN: {cm[1,0]:4d}  |  TP: {cm[1,1]:4d}")

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)

ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=['Negative', 'Positive'],
       yticklabels=['Negative', 'Positive'],
       title=f'Confusion Matrix: {top_emotion_idx}',
       ylabel='True label',
       xlabel='Predicted label')

# Add text annotations
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('deberta_v3_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Chart 5 saved: 'deberta_v3_confusion_matrix.png'")
plt.show()

# ============================================================================
# STEP 15: SUMMARY REPORT
# ============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY REPORT")
print("="*70)

print(f"""
DeBERTa-v3-base Go-Emotions Evaluation
{'='*70}

MODEL INFORMATION:
  • Model: mrm8488/deberta-v3-base-go-emotions
  • Architecture: DeBERTa-v3
  • Parameters: ~183M
  • Device: {'CUDA (GPU)' if device == 0 else 'CPU'}

DATASET:
  • Name: go_emotions (simplified)
  • Test samples: {num_items:,}
  • Emotion categories: {num_labels}
  • Avg labels per sample: {avg_labels_per_sample:.2f}

EVALUATION RESULTS (Threshold = 0.5):
  • Overall Accuracy:  {overall_accuracy:.4f}
  • Overall Precision: {overall_precision:.4f}
  • Overall Recall:    {overall_recall:.4f}
  • Overall F1 Score:  {overall_f1:.4f}

BEST PERFORMING EMOTIONS (by F1):
""")

top_5_emotions = per_label_results.nlargest(5, 'f1')[['f1', 'precision', 'recall', 'support']]
for idx, row in top_5_emotions.iterrows():
    print(f"  • {idx:15s}: F1={row['f1']:.3f}, P={row['precision']:.3f}, R={row['recall']:.3f}, n={row['support']}")

print(f"""
WORST PERFORMING EMOTIONS (by F1):
""")

bottom_5_emotions = per_label_results.nsmallest(5, 'f1')[['f1', 'precision', 'recall', 'support']]
for idx, row in bottom_5_emotions.iterrows():
    print(f"  • {idx:15s}: F1={row['f1']:.3f}, P={row['precision']:.3f}, R={row['recall']:.3f}, n={row['support']}")

print(f"""
OPTIMAL THRESHOLDS:
  • Mean F1 improvement: {f1_improvement:+.2f}%
  • Optimal F1 Score: {optimal_df['f1'].mean():.4f}

OUTPUT FILES:
  ✓ deberta_v3_results_threshold_0.5.csv
  ✓ deberta_v3_results_optimal_thresholds.csv
  ✓ deberta_v3_f1_scores.png
  ✓ deberta_v3_metrics_comparison.png
  ✓ deberta_v3_label_distribution.png
  ✓ deberta_v3_optimal_thresholds.png
  ✓ deberta_v3_confusion_matrix.png

{'='*70}
EVALUATION COMPLETE!
{'='*70}
""")

print("\n🎉 All done! Your DeBERTa-v3 evaluation is complete.")
