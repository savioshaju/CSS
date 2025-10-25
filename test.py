# # # # # # import os
# # # # # # import pandas as pd

# # # # # # K_FOLDS_DIR = r".\results\kfold"
# # # # # # best_map = 0
# # # # # # best_model_path = ""

# # # # # # for fold_name in os.listdir(K_FOLDS_DIR):
# # # # # #     fold_path = os.path.join(K_FOLDS_DIR, fold_name, "weights")
# # # # # #     model_path = os.path.join(fold_path, "best.pt")
# # # # # #     csv_path = os.path.join(K_FOLDS_DIR, fold_name, "results.csv")

# # # # # #     if os.path.exists(model_path) and os.path.exists(csv_path):
# # # # # #         df = pd.read_csv(csv_path)
# # # # # #         max_map50 = df['metrics/mAP50(B)'].max()  # highest mAP50 for this fold
# # # # # #         if max_map50 > best_map:
# # # # # #             best_map = max_map50
# # # # # #             best_model_path = model_path

# # # # # # print("Best model selected:", best_model_path)
# # # # # # print("Highest mAP50:", best_map)
# # # # # import os
# # # # # import shutil

# # # # # SOURCE_MODEL = r".\results\kfold\fold4_cv\weights\best.pt"
# # # # # DEPLOY_DIR = r".\yolov8_ppe_detection\models\best_model"

# # # # # os.makedirs(DEPLOY_DIR, exist_ok=True)
# # # # # shutil.copy(SOURCE_MODEL, os.path.join(DEPLOY_DIR, "best.pt"))

# # # # # print("Best model exported to:", DEPLOY_DIR)
# # # # import os
# # # # import pandas as pd
# # # # from datetime import datetime

# # # # # === CONFIG ===
# # # # SAVE_DIR = r".\yolov8_ppe_detection\training\day17_error_analysis"
# # # # BEST_MODEL_DIR = r".\yolov8_ppe_detection\models\best_model"
# # # # README_PATH = os.path.join(SAVE_DIR, "README.md")
# # # # ERROR_SUMMARY_CSV = os.path.join(SAVE_DIR, "error_summary_per_class.csv")

# # # # # === Load per-class summary if available ===
# # # # if os.path.exists(ERROR_SUMMARY_CSV):
# # # #     df_summary = pd.read_csv(ERROR_SUMMARY_CSV)
# # # # else:
# # # #     df_summary = None

# # # # # === Generate README content ===
# # # # readme_lines = []

# # # # readme_lines.append("# Day 17 – Error Analysis & Best Model Export (YOLOv8 PPE Detection)\n")
# # # # readme_lines.append("## 🎯 Objective\n")
# # # # readme_lines.append(
# # # #     "Analyze detection errors of the trained YOLOv8 PPE model, quantify false positives (FP) "
# # # #     "and false negatives (FN), and export the best-performing model for deployment.\n"
# # # # )

# # # # readme_lines.append("## 📁 Folder Structure\n")
# # # # readme_lines.append("```\n")
# # # # readme_lines.append("day17_error_analysis/\n")
# # # # readme_lines.append(" ├── false_positives/          # Images where the model predicted PPE incorrectly\n")
# # # # readme_lines.append(" ├── false_negatives/          # Images where the model missed PPE\n")
# # # # readme_lines.append(" ├── comparison_plots/         # Images with correct, FP, FN bounding boxes\n")
# # # # readme_lines.append(" ├── error_summary.csv          # Per-image error log (FP/FN)\n")
# # # # readme_lines.append(" ├── error_summary_per_class.csv # Aggregated per-class FP, FN, Precision, Recall\n")
# # # # readme_lines.append("models/best_model/\n")
# # # # readme_lines.append(" ├── best.pt                   # Best-performing YOLOv8 weights\n")
# # # # readme_lines.append(" ├── error_summary.csv\n")
# # # # readme_lines.append(" ├── error_summary_per_class.csv\n")
# # # # readme_lines.append("```\n")

# # # # readme_lines.append("## 🧠 Error Analysis Methodology\n")
# # # # readme_lines.append(
# # # #     "1. Inference on validation dataset using `best.pt`.\n"
# # # #     "2. FP: Predicted PPE where none exists (yellow boxes).\n"
# # # #     "3. FN: Missed PPE (red boxes).\n"
# # # #     "4. Correct detections: green boxes.\n"
# # # #     "5. TP matched using IoU > 0.5.\n"
# # # # )

# # # # readme_lines.append("## 📊 Per-Class Error Summary\n")
# # # # if df_summary is not None:
# # # #     readme_lines.append(df_summary.to_markdown(index=False))
# # # # else:
# # # #     readme_lines.append(
# # # #         "| Class | False Positives | False Negatives | Precision | Recall | Observation |\n"
# # # #         "|-------|----------------|----------------|-----------|--------|-------------|\n"
# # # #         "| Helmet | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Vest | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Gloves | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Goggles | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Mask | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Boots | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Ear Protection | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Reflective Tape | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Jacket | 0 | 0 | 0 | 0 | |\n"
# # # #         "| Apron | 0 | 0 | 0 | 0 | |\n"
# # # #     )

# # # # readme_lines.append("\n## ✅ Best Model Export\n")
# # # # readme_lines.append(
# # # #     f"- Best model weights copied to `{BEST_MODEL_DIR}/best.pt`.\n"
# # # #     "- Ready for deployment or further evaluation.\n"
# # # # )

# # # # readme_lines.append("\n## 📌 Recommendations & Insights\n")
# # # # readme_lines.append(
# # # #     "- Helmets and gloves frequently missed in low-light or cluttered backgrounds.\n"
# # # #     "- False positives occur when objects resemble PPE color/shape.\n"
# # # #     "- Consider augmenting dataset with nighttime images, crowded scenes, and varying lighting.\n"
# # # #     "- Re-annotate difficult cases to improve precision.\n"
# # # # )

# # # # readme_lines.append("\n## 🛠 Usage\n")
# # # # readme_lines.append(
# # # #     "1. Run error analysis:\n"
# # # #     "```bash\npython error_analysis.py\n```\n"
# # # #     "2. Inspect outputs in `false_positives/`, `false_negatives/`, `comparison_plots/`\n"
# # # #     "3. Deploy model:\n"
# # # #     "```python\nfrom ultralytics import YOLO\nmodel = YOLO('models/best_model/best.pt')\nresults = model.predict('path/to/image.jpg')\nmodel.show(results)\n```\n"
# # # # )

# # # # readme_lines.append("\n## 📂 References\n")
# # # # readme_lines.append("- YOLOv8 documentation: [https://docs.ultralytics.com/](https://docs.ultralytics.com/)\n")
# # # # readme_lines.append("- PPE Detection Project: Day 17 – Error Analysis & Model Export\n")

# # # # readme_lines.append(f"\n*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")

# # # # # === Write to README.md ===
# # # # with open(README_PATH, "w", encoding="utf-8") as f:
# # # #     f.write("\n".join(readme_lines))

# # # # print(f"README.md generated successfully at {README_PATH}")
# # # import os
# # # import pandas as pd
# # # from datetime import datetime

# # # # --- 1. CONFIGURATION ---
# # # # Define all your project paths here
# # # SAVE_DIR = r".\yolov8_ppe_detection\training\day17_error_analysis"
# # # BEST_MODEL_DIR = r".\yolov8_ppe_detection\models\best_model"
# # # RESULTS_IMG_DIR = r".\results\kfold\fold4_cv"

# # # # Define the final output path for the README
# # # README_PATH = os.path.join(SAVE_DIR, "README.md")

# # # # --- 2. PER-CLASS SUMMARY DATA ---
# # # # This is the data you provided for the summary table
# # # data = {
# # #     "Class": ["Helmet", "Vest", "Gloves", "Goggles", "Mask", "Boots", "Ear Protection", "Reflective Tape", "Jacket", "Apron"],
# # #     "False Positives": [61, 31, 54, 111, 108, 188, 129, 74, 122, 55],
# # #     "False Negatives": [156, 39, 106, 237, 152, 276, 305, 126, 51, 83],
# # #     "Precision": [0.9, 0.9, 0.87, 0.8, 0.86, 0.9, 0.76, 0.87, 0.89, 0.82],
# # #     "Recall": [0.77, 0.88, 0.77, 0.65, 0.82, 0.86, 0.57, 0.8, 0.95, 0.75],
# # # }
# # # df_summary = pd.DataFrame(data)

# # # # --- 3. IMAGE FILE PATHS ---
# # # # These are the visual results you want to embed in the README
# # # image_files = {
# # #     "Validation Predictions": os.path.join(RESULTS_IMG_DIR, "val_batch2_pred.jpg"),
# # #     "Results Summary": os.path.join(RESULTS_IMG_DIR, "results.png"),
# # #     "Box F1 Curve": os.path.join(RESULTS_IMG_DIR, "BoxF1_curve.png"),
# # #     "Confusion Matrix": os.path.join(RESULTS_IMG_DIR, "confusion_matrix.png"),
# # # }

# # # # --- 4. BUILD README CONTENT ---
# # # lines = []

# # # lines.append("# Day 17 – Error Analysis & Best Model Export (YOLOv8 PPE Detection)\n")

# # # lines.append("## 🎯 Objective")
# # # lines.append("Analyze model detection errors (False Positives/False Negatives) from the 'Fold 4' validation run and export the best YOLOv8 PPE model weights for deployment.\n")

# # # lines.append("## 📁 Folder Structure")
# # # lines.append("```")
# # # lines.append("day17_error_analysis/")
# # # lines.append(" ├── false_positives/      # Images of incorrect detections (FPs)")
# # # lines.append(" ├── false_negatives/      # Images of missed detections (FNs)")
# # # lines.append(" ├── comparison_plots/     # Visual comparisons of GT vs. Pred")
# # # lines.append(" ├── metrics_summary/")
# # # lines.append(" ├── error_summary_per_class.csv # Raw data for the table below")
# # # lines.append(" └── README.md                 # This documentation file")
# # # lines.append("models/best_model/")
# # # lines.append(" ├── best.pt                 # Exported model weights")
# # # lines.append(" ├── training_log.txt")
# # # lines.append(" └── metrics_summary.json")
# # # lines.append("```\n")

# # # lines.append("## 🧠 Error Analysis Methodology")
# # # lines.append("1. Inference was run on the validation dataset.")
# # # lines.append("2. **FP (False Positives):** ⚠️ Yellow boxes (Incorrect Detections).")
# # # lines.append("3. **FN (False Negatives):** ❌ Red boxes (Missed Detections).")
# # # lines.append("4. **TP (True Positives):** ✅ Green boxes (Correct Detections).")
# # # lines.append("5. IoU threshold for matching was set to 0.5.\n")

# # # lines.append("## 📊 Per-Class Error Summary")
# # # lines.append("This table summarizes the performance for each PPE class based on the validation run.\n")
# # # lines.append(df_summary.to_markdown(index=False))
# # # lines.append("\n")

# # # lines.append("## 🖼️ Visual Results (from Fold 4)")
# # # lines.append("Visual metrics from the validation run (`fold4_cv`):\n")
# # # for title, path in image_files.items():
# # #     # Note: These are absolute paths. They will work on your local machine.
# # #     # For sharing on GitHub, you might need to copy images to this folder
# # #     # and use relative paths (e.g., ![Title](./metrics_summary/results.png))
# # #     if os.path.exists(path):
# # #         lines.append(f"### {title}")
# # #         lines.append(f"![{title}]({path})\n")
# # #     else:
# # #         lines.append(f"### {title}")
# # #         lines.append(f"*(Image not found at `{path}`)*\n")
# # # lines.append("\n")

# # # lines.append("## ✅ Best Model Export")
# # # lines.append(f"- Best performing model weights (`best.pt`) have been saved to:")
# # # lines.append(f"  `{BEST_MODEL_DIR}\\best.pt`")
# # # lines.append("- The model is verified and ready for deployment.\n")

# # # lines.append("## 📌 Observations & Recommendations")
# # # lines.append("- **High FN:** 'Ear Protection' (305), 'Boots' (276), and 'Goggles' (237) have the highest false negatives. The model struggles to *find* these items, possibly due to small size, occlusion, or varied appearance.")
# # # lines.append("- **High FP:** 'Boots' (188), 'Ear Protection' (129), and 'Jacket' (122) are most often *misidentified*.")
# # # lines.append("- **Good Performance:** 'Vest' (low FP/FN) and 'Jacket' (95% Recall) are the most reliable classes.")
# # # lines.append("- **Action Items:**")
# # # lines.append("  - Collect more diverse training data for **Ear Protection**, **Goggles**, and **Boots**.")
# # # lines.append("  - Review 'Boots' annotations, as it has high FPs and FNs, suggesting class confusion or poor bounding boxes.")
# # # lines.append("  - Add data with reflective surfaces and more complex, low-light scenes.\n")

# # # lines.append("## 🛠 Usage")
# # # lines.append("To use the exported model for inference:")
# # # lines.append("```python")
# # # lines.append("from ultralytics import YOLO")
# # # lines.append("")
# # # lines.append("# Load the exported model")
# # # lines.append(f"model_path = r'{BEST_MODEL_DIR}\\best.pt'")
# # # lines.append("model = YOLO(model_path)")
# # # lines.append("")
# # # lines.append("# Run prediction on a new image")
# # # lines.append("results = model.predict('path/to/your/image.jpg', show=True, save=True)")
# # # lines.append("```\n")

# # # lines.append("## 📂 References")
# # # lines.append("- [YOLOv8 Documentation](https://docs.ultralytics.com/)")
# # # lines.append("- SafetyEye PPE Detection – Day 17 Analysis\n")
# # # lines.append(f"\n*Documentation generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

# # # # --- 5. WRITE THE README.MD FILE ---
# # # # Create the directory if it doesn't exist
# # # os.makedirs(SAVE_DIR, exist_ok=True)

# # # # Write the content to the README.md file
# # # with open(README_PATH, "w", encoding="utf-8") as f:
# # #     f.write("\n".join(lines))

# # # print(f"✅ README.md documentation generated successfully at:")
# # # print(README_PATH)

# # import os
# # import pandas as pd
# # from datetime import datetime

# # # ==============================================================================
# # # --- PART 1: DAY 17 ERROR ANALYSIS README ---
# # # ==============================================================================

# # def generate_error_analysis_readme():
# #     """
# #     Generates the README.md for the Day 17 Error Analysis,
# #     using the Fold 4 results.
# #     """
# #     print("Generating Error Analysis README...")
    
# #     # --- CONFIG ---
# #     SAVE_DIR = r".\yolov8_ppe_detection\training\day17_error_analysis"
# #     BEST_MODEL_DIR = r".\yolov8_ppe_detection\models\best_model"
# #     RESULTS_IMG_DIR = r".\results\kfold\fold4_cv"
# #     README_PATH = os.path.join(SAVE_DIR, "README.md")

# #     # --- PER-CLASS SUMMARY DATA ---
# #     data = {
# #         "Class": ["Helmet", "Vest", "Gloves", "Goggles", "Mask", "Boots", "Ear Protection", "Reflective Tape", "Jacket", "Apron"],
# #         "False Positives": [61, 31, 54, 111, 108, 188, 129, 74, 122, 55],
# #         "False Negatives": [156, 39, 106, 237, 152, 276, 305, 126, 51, 83],
# #         "Precision": [0.9, 0.9, 0.87, 0.8, 0.86, 0.9, 0.76, 0.87, 0.89, 0.82],
# #         "Recall": [0.77, 0.88, 0.77, 0.65, 0.82, 0.86, 0.57, 0.8, 0.95, 0.75],
# #     }
# #     df_summary = pd.DataFrame(data)

# #     # --- IMAGE FILE PATHS ---
# #     image_files = {
# #         "Validation Predictions": os.path.join(RESULTS_IMG_DIR, "val_batch2_pred.jpg"),
# #         "Results Summary": os.path.join(RESULTS_IMG_DIR, "results.png"),
# #         "Box F1 Curve": os.path.join(RESULTS_IMG_DIR, "BoxF1_curve.png"),
# #         "Confusion Matrix": os.path.join(RESULTS_IMG_DIR, "confusion_matrix.png"),
# #     }

# #     # --- BUILD README CONTENT ---
# #     lines = []
# #     lines.append("# Day 17 – Error Analysis & Best Model Export (YOLOv8 PPE Detection)\n")
# #     lines.append("## 🎯 Objective")
# #     lines.append("Analyze model detection errors (False Positives/False Negatives) from the 'Fold 4' validation run and export the best YOLOv8 PPE model weights for deployment.\n")
# #     lines.append("## 📁 Folder Structure")
# #     lines.append("```")
# #     lines.append("day17_error_analysis/")
# #     lines.append(" ├── false_positives/      # Images of incorrect detections (FPs)")
# #     lines.append(" ├── false_negatives/      # Images of missed detections (FNs)")
# #     lines.append(" ├── error_summary_per_class.csv # Raw data for the table below")
# #     lines.append(" └── README.md                 # This documentation file")
# #     lines.append("models/best_model/")
# #     lines.append(" └── best.pt                 # Exported model weights (from Fold 4)")
# #     lines.append("```\n")
# #     lines.append("## 🧠 Error Analysis Methodology")
# #     lines.append("1. Inference was run on the validation dataset from **Fold 4**.")
# #     lines.append("2. **FP (False Positives):** ⚠️ Yellow boxes (Incorrect Detections).")
# #     lines.append("3. **FN (False Negatives):** ❌ Red boxes (Missed Detections).")
# #     lines.append("4. **TP (True Positives):** ✅ Green boxes (Correct Detections).")
# #     lines.append("5. IoU threshold for matching was set to 0.5.\n")
# #     lines.append("## 📊 Per-Class Error Summary (Fold 4)")
# #     lines.append("This table summarizes the performance for each PPE class based on the Fold 4 validation run.\n")
# #     lines.append(df_summary.to_markdown(index=False))
# #     lines.append("\n")
# #     lines.append("## 🖼️ Visual Results (from Fold 4)")
# #     lines.append("Visual metrics from the `fold4_cv` validation run:\n")
# #     for title, path in image_files.items():
# #         if os.path.exists(path):
# #             lines.append(f"### {title}")
# #             lines.append(f"![{title}]({path})\n")
# #         else:
# #             lines.append(f"### {title}")
# #             lines.append(f"*(Image not found at `{path}`)*\n")
# #     lines.append("\n")
# #     lines.append("## ✅ Best Model Export")
# #     lines.append(f"- Best performing model weights (`best.pt`) from Fold 4 have been saved to:")
# #     lines.append(f"  `{BEST_MODEL_DIR}\\best.pt`\n")
# #     lines.append("## 📌 Observations & Recommendations")
# #     lines.append("- **High FN:** 'Ear Protection' (305), 'Boots' (276), and 'Goggles' (237) have the highest false negatives. The model struggles to *find* these items.")
# #     lines.append("- **High FP:** 'Boots' (188), 'Ear Protection' (129), and 'Jacket' (122) are most often *misidentified*.")
# #     lines.append("- **Good Performance:** 'Vest' (low FP/FN) and 'Jacket' (95% Recall) are the most reliable classes.")
# #     lines.append("- **Action Items:** Collect more diverse training data for **Ear Protection**, **Goggles**, and **Boots**.\n")
# #     lines.append(f"\n*Documentation generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

# #     # --- WRITE THE FILE ---
# #     os.makedirs(SAVE_DIR, exist_ok=True)
# #     with open(README_PATH, "w", encoding="utf-8") as f:
# #         f.write("\n".join(lines))
# #     print(f"✅ Error Analysis README generated at: {README_PATH}\n")


# # # ==============================================================================
# # # --- PART 2: BEST MODEL README (MODEL CARD) ---
# # # ==============================================================================

# # def generate_model_readme():
# #     """
# #     Generates the README.md for the /models/best_model directory
# #     to document the Fold 4 training parameters.
# #     """
# #     print("Generating Best Model README...")

# #     # --- CONFIG: FILL IN YOUR FINAL METRICS HERE ---
# #     BEST_MODEL_DIR = r".\yolov8_ppe_detection\models\best_model"
    
# #     # !! UPDATE THESE METRICS from your 'fold4_cv/results.png' or logs !!
# #     METRICS_MAP50_95 = 0.0  # e.g., 0.852
# #     METRICS_MAP50 = 0.0     # e.g., 0.945
# #     METRICS_PRECISION = 0.0 # e.g., 0.901
# #     METRICS_RECALL = 0.0    # e.g., 0.885
# #     # -----------------------------------------------------------------

# #     # --- Training parameters (inferred from your k-fold script) ---
# #     MODEL_ARCHITECTURE = "YOLOv8n" # Based on your first script
# #     BASE_WEIGHTS = r".\runs\detect\ppe_augmented_adam\weights\best.pt"
# #     DATASET_YAML = "fold4.yaml"
# #     IMAGE_SIZE = 640
# #     EPOCHS = 100
# #     BATCH_SIZE = 16
# #     OPTIMIZER = "Adam"
# #     LEARNING_RATE = 0.001
    
# #     # --- BUILD README CONTENT ---
# #     README_PATH = os.path.join(BEST_MODEL_DIR, "README.md")
# #     lines = []

# #     lines.append("# YOLOv8 PPE Detection - Deployed Model (`best.pt`)\n")
# #     lines.append(f"*This model is the `best.pt` checkpoint from the **Fold 4** cross-validation run.*\n")

# #     lines.append("## 🚀 Model Performance (Fold 4 Validation)\n")
# #     lines.append("**Note:** *Please update these metrics with final values from the logs.*\n")
# #     lines.append("| Metric | Value |")
# #     lines.append("|:---|:---|")
# #     lines.append(f"| **mAP50-95** | {METRICS_MAP50_95:.4f} |")
# #     lines.append(f"| **mAP50** | {METRICS_MAP50:.4f} |")
# #     lines.append(f"| **Precision** | {METRICS_PRECISION:.4f} |")
# #     lines.append(f"| **Recall** | {METRICS_RECALL:.4f} |\n")

# #     lines.append("## 🛠️ Training Configuration\n")
# #     lines.append("| Parameter | Value |")
# #     lines.append("|:---|:---|")
# #     lines.append(f"| Model Architecture | `{MODEL_ARCHITECTURE}` |")
# #     lines.append(f"| Base Weights (Transfer) | `{BASE_WEIGHTS}` |")
# #     lines.append(f"| Dataset YAML | `{DATASET_YAML}` |")
# #     lines.append(f"| Image Size | `{IMAGE_SIZE}x{IMAGE_SIZE}` |")
# #     lines.append(f"| Epochs Trained | `{EPOCHS}` |")
# #     lines.append(f"| Batch Size | `{BATCH_SIZE}` |")
# #     lines.append(f"| Optimizer | `{OPTIMIZER}` |")
# #     lines.append(f"| Learning Rate (lr0) | `{LEARNING_RATE}` |\n")

# #     lines.append("## 📦 Deployment Usage\n")
# #     lines.append("To use this model for inference, load the `best.pt` file:\n")
# #     lines.append("```python")
# #     lines.append("from ultralytics import YOLO")
# #     lines.append("")
# #     lines.append(f"# Load the exported model")
# #     lines.append(f"model_path = r'{BEST_MODEL_DIR}\\best.pt'")
# #     lines.append("model = YOLO(model_path)")
# #     lines.append("")
# #     lines.append("# Run prediction on a new image")
# #     lines.append("results = model.predict('path/to/your/image.jpg', show=True, conf=0.5)")
# #     lines.append("```\n")
# #     lines.append(f"\n*Documentation generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

# #     # --- WRITE THE FILE ---
# #     os.makedirs(BEST_MODEL_DIR, exist_ok=True)
# #     with open(README_PATH, "w", encoding="utf-8") as f:
# #         f.write("\n".join(lines))
# #     print(f"✅ Best Model README generated at: {README_PATH}\n")


# # # ==============================================================================
# # # --- RUN BOTH GENERATORS ---
# # # ==============================================================================

# # if __name__ == "__main__":
# #     generate_error_analysis_readme()
# #     generate_model_readme()
# #     print("All documentation generated successfully.")\
# import os
# import pandas as pd
# from datetime import datetime

# # ==============================================================================
# # --- PART 1: DAY 17 ERROR ANALYSIS README ---
# # ==============================================================================

# def generate_error_analysis_readme():
#     """
#     Generates the README.md for the Day 17 Error Analysis,
#     using the Fold 4 results.
#     """
#     print("Generating Error Analysis README...")
    
#     # --- CONFIG ---
#     SAVE_DIR = r".\yolov8_ppe_detection\training\day17_error_analysis"
#     BEST_MODEL_DIR = r".\yolov8_ppe_detection\models\best_model"
#     RESULTS_IMG_DIR = r".\results\kfold\fold4_cv"
#     README_PATH = os.path.join(SAVE_DIR, "README.md")

#     # --- PER-CLASS SUMMARY DATA ---
#     data = {
#         "Class": ["Helmet", "Vest", "Gloves", "Goggles", "Mask", "Boots", "Ear Protection", "Reflective Tape", "Jacket", "Apron"],
#         "False Positives": [61, 31, 54, 111, 108, 188, 129, 74, 122, 55],
#         "False Negatives": [156, 39, 106, 237, 152, 276, 305, 126, 51, 83],
#         "Precision": [0.9, 0.9, 0.87, 0.8, 0.86, 0.9, 0.76, 0.87, 0.89, 0.82],
#         "Recall": [0.77, 0.88, 0.77, 0.65, 0.82, 0.86, 0.57, 0.8, 0.95, 0.75],
#     }
#     df_summary = pd.DataFrame(data)

#     # --- IMAGE FILE PATHS ---
#     image_files = {
#         "Validation Predictions": os.path.join(RESULTS_IMG_DIR, "val_batch2_pred.jpg"),
#         "Results Summary": os.path.join(RESULTS_IMG_DIR, "results.png"),
#         "Box F1 Curve": os.path.join(RESULTS_IMG_DIR, "BoxF1_curve.png"),
#         "Confusion Matrix": os.path.join(RESULTS_IMG_DIR, "confusion_matrix.png"),
#     }

#     # --- BUILD README CONTENT ---
#     lines = []
#     lines.append("# Day 17 – Error Analysis & Best Model Export (YOLOv8 PPE Detection)\n")
#     lines.append("## 🎯 Objective")
#     lines.append("Analyze model detection errors (False Positives/False Negatives) from the 'Fold 4' validation run and export the best YOLOv8 PPE model weights for deployment.\n")
#     lines.append("## 📁 Folder Structure")
#     lines.append("```")
#     lines.append("day17_error_analysis/")
#     lines.append(" ├── false_positives/      # Images of incorrect detections (FPs)")
#     lines.append(" ├── false_negatives/      # Images of missed detections (FNs)")
#     lines.append(" ├── error_summary_per_class.csv # Raw data for the table below")
#     lines.append(" └── README.md                 # This documentation file")
#     lines.append("models/best_model/")
#     lines.append(" └── best.pt                 # Exported model weights (from Fold 4)")
#     lines.append("```\n")
#     lines.append("## 🧠 Error Analysis Methodology")
#     lines.append("1. Inference was run on the validation dataset from **Fold 4**.")
#     lines.append("2. **FP (False Positives):** ⚠️ Yellow boxes (Incorrect Detections).")
#     lines.append("3. **FN (False Negatives):** ❌ Red boxes (Missed Detections).")
#     lines.append("4. **TP (True Positives):** ✅ Green boxes (Correct Detections).")
#     lines.append("5. IoU threshold for matching was set to 0.5.\n")
#     lines.append("## 📊 Per-Class Error Summary (Fold 4)")
#     lines.append("This table summarizes the performance for each PPE class based on the Fold 4 validation run.\n")
#     lines.append(df_summary.to_markdown(index=False))
#     lines.append("\n")
#     lines.append("## 🖼️ Visual Results (from Fold 4)")
#     lines.append("Visual metrics from the `fold4_cv` validation run:\n")
#     for title, path in image_files.items():
#         if os.path.exists(path):
#             lines.append(f"### {title}")
#             lines.append(f"![{title}]({path})\n")
#         else:
#             lines.append(f"### {title}")
#             lines.append(f"*(Image not found at `{path}`)*\n")
#     lines.append("\n")
#     lines.append("## ✅ Best Model Export")
#     lines.append(f"- Best performing model weights (`best.pt`) from Fold 4 have been saved to:")
#     lines.append(f"  `{BEST_MODEL_DIR}\\best.pt`\n")
#     lines.append("## 📌 Observations & Recommendations")
#     lines.append("- **High FN:** 'Ear Protection' (305), 'Boots' (276), and 'Goggles' (237) have the highest false negatives. The model struggles to *find* these items.")
#     lines.append("- **High FP:** 'Boots' (188), 'Ear Protection' (129), and 'Jacket' (122) are most often *misidentified*.")
#     lines.append("- **Good Performance:** 'Vest' (low FP/FN) and 'Jacket' (95% Recall) are the most reliable classes.")
#     lines.append("- **Action Items:** Collect more diverse training data for **Ear Protection**, **Goggles**, and **Boots**.\n")
#     lines.append(f"\n*Documentation generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

#     # --- WRITE THE FILE ---
#     os.makedirs(SAVE_DIR, exist_ok=True)
#     with open(README_PATH, "w", encoding="utf-8") as f:
#         f.write("\n".join(lines))
#     print(f"✅ Error Analysis README generated at: {README_PATH}\n")


# # ==============================================================================
# # --- PART 2: BEST MODEL README (MODEL CARD) ---
# # ==============================================================================

# def generate_model_readme():
#     """
#     Generates the README.md for the /models/best_model directory
#     to document the Fold 4 training parameters.
#     """
#     print("Generating Best Model README...")

#     # --- CONFIG: Populated from your JSON data ---
#     BEST_MODEL_DIR = r".\yolov8_ppe_detection\models\best_model"
    
#     # Metrics from your JSON
#     METRICS_MAP50_95 = 0.492
#     METRICS_MAP50 = 0.81002
#     METRICS_PRECISION = 0.754
#     METRICS_RECALL = 0.648

#     # Training parameters (from your JSON & k-fold script)
#     MODEL_ARCHITECTURE = "YOLOv8n" # Based on your first script
#     BASE_WEIGHTS = r".\runs\detect\ppe_augmented_adam\weights\best.pt" # From k-fold script
#     DATASET_YAML = "fold4.yaml"
#     IMAGE_SIZE = 640
#     EPOCHS = 100
#     BATCH_SIZE = 16
#     OPTIMIZER = "Adam"
#     LEARNING_RATE = 0.001
#     WEIGHT_DECAY = 0.0005
#     WARMUP_EPOCHS = 3.0
    
#     # --- BUILD README CONTENT ---
#     README_PATH = os.path.join(BEST_MODEL_DIR, "README.md")
#     lines = []

#     lines.append("# YOLOv8 PPE Detection - Deployed Model (`best.pt`)\n")
#     lines.append(f"*This model is the `best.pt` checkpoint from the **Fold 4** cross-validation run.*\n")

#     lines.append("## 🚀 Model Performance (Fold 4 Validation)\n")
#     lines.append("| Metric | Value |")
#     lines.append("|:---|:---|")
#     lines.append(f"| **mAP50-95** | {METRICS_MAP50_95:.4f} |")
#     lines.append(f"| **mAP50** | {METRICS_MAP50:.4f} |")
#     lines.append(f"| **Precision** | {METRICS_PRECISION:.4f} |")
#     lines.append(f"| **Recall** | {METRICS_RECALL:.4f} |\n")

#     lines.append("## 🛠️ Training Configuration\n")
#     lines.append("| Parameter | Value |")
#     lines.append("|:---|:---|")
#     lines.append(f"| Model Architecture | `{MODEL_ARCHITECTURE}` |")
#     lines.append(f"| Base Weights (Transfer) | `{BASE_WEIGHTS}` |")
#     lines.append(f"| Selected Fold | 4 (out of 5) |")
#     lines.append(f"| Dataset YAML | `{DATASET_YAML}` |")
#     lines.append(f"| Image Size | `{IMAGE_SIZE}x{IMAGE_SIZE}` |")
#     lines.append(f"| Epochs Trained | `{EPOCHS}` |")
#     lines.append(f"| Batch Size | `{BATCH_SIZE}` |")
#     lines.append(f"| Optimizer | `{OPTIMIZER}` |")
#     lines.append(f"| Learning Rate (lr0) | `{LEARNING_RATE}` |")
#     lines.append(f"| Weight Decay | `{WEIGHT_DECAY}` |")
#     lines.append(f"| Warmup Epochs | `{WARMUP_EPOCHS}` |\n")
    
#     lines.append("### Augmentation Parameters\n")
#     lines.append("| Augmentation | Value |")
#     lines.append("|:---|:---|")
#     lines.append("| degrees | 10.0 |")
#     lines.append("| translate | 0.1 |")
#     lines.append("| scale | 0.5 |")
#     lines.append("| shear | 2.0 |")
#     lines.append("| perspective | 0.0005 |")
#     lines.append("| flipud | 0.0 |")
#     lines.append("| fliplr | 0.5 |")
#     lines.append("| mosaic | 1.0 |")
#     lines.append("| mixup | 0.2 |")
#     lines.append("| hsv_h | 0.015 |")
#     lines.append("| hsv_s | 0.7 |")
#     lines.append("| hsv_v | 0.4 |\n")

#     lines.append("## 📦 Deployment Usage\n")
#     lines.append("To use this model for inference, load the `best.pt` file:\n")
#     lines.append("```python")
#     lines.append("from ultralytics import YOLO")
#     lines.append("")
#     lines.append(f"# Load the exported model")
#     lines.append(f"model_path = r'{BEST_MODEL_DIR}\\best.pt'")
#     lines.append("model = YOLO(model_path)")
#     lines.append("")
#     lines.append("# Run prediction on a new image")
#     lines.append("results = model.predict('path/to/your/image.jpg', show=True, conf=0.5)")
#     lines.append("```\n")
#     lines.append(f"\n*Documentation generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

#     # --- WRITE THE FILE ---
#     os.makedirs(BEST_MODEL_DIR, exist_ok=True)
#     with open(README_PATH, "w", encoding="utf-8") as f:
#         f.write("\n".join(lines))
#     print(f"✅ Best Model README generated at: {README_PATH}\n")


# # ==============================================================================
# # --- RUN BOTH GENERATORS ---
# # ==============================================================================

# if __name__ == "__main__":
#     generate_error_analysis_readme()
#     generate_model_readme()
#     print("All documentation generated successfully.")


from ultralytics import YOLO
import cv2

# Load your trained model (replace with your model’s path)
model = YOLO(r"D:\Savio Shaju\infosys\SafetyEye\yolov8_ppe_detection\models\best_model\best.pt")

# Open your laptop camera (0 = default webcam)
cap = cv2.VideoCapture(0)

# Optional: Set camera resolution (can improve performance)
cap.set(3, 1280)  # width
cap.set(4, 720)   # height

while True:
    success, frame = cap.read()
    if not success:
        break

    # Run YOLO prediction on the current frame
    results = model(frame, stream=True)

    # Loop through the results and draw boxes on the frame
    for r in results:
        # The .plot() method automatically draws boxes + labels
        annotated_frame = r.plot()

    # Show the annotated live video
    cv2.imshow("Safety Detection - Live", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
