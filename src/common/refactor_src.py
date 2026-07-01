import os
import shutil
from pathlib import Path

def move_files(base_dir):
    # 3. Src
    src_dir = base_dir / "src"
    if src_dir.exists():
        # Mapping rules
        mappings = {
            "d2_preprocessing.py": "preprocessing",
            "d3_candidate_extraction.py": "candidate_generation",
            "d2_5_line_segmentation.py": "candidate_generation",
            "d1_5_b_feature_extraction.py": "scoring",
            "d2_2_consensus_scoring.py": "scoring",
            "d2_2_5_disagreement.py": "scoring",
            "d3_1_template_matching.py": "template_matching",
            "d3_5_retrieval_classifier.py": "template_matching",
            "d3_2_hu_knn.py": "verification",
            "d3_3_hog_knn.py": "verification",
            "d3_4_hog_svm.py": "verification",
            "d1_5_ui.py": "visualization",
            "d3_10_paragraph_reconstruction.py": "visualization",
            "d3_11_visual_dashboard.py": "visualization",
            "d3_6_learning_curves.py": "benchmarking",
            "d3_7_failure_analysis.py": "benchmarking",
            "d3_8_model_comparison.py": "benchmarking",
            "d3_9_sld_transferability.py": "benchmarking",
            "d3_10_5_symbol_coverage.py": "benchmarking",
            "d2_6_dataset_audit.py": "benchmarking",
            "d2_7_error_analysis.py": "benchmarking",
            "d2_8_effort_analysis.py": "benchmarking",
            "d2_9_readiness_assessment.py": "benchmarking",
            "d1_inventory.py": "diagnostics",
            "d4_segmentation_audit.py": "diagnostics",
            "d5_transcriptions.py": "diagnostics",
            "d6_alignment_study.py": "diagnostics",
            "d7_symbol_coverage.py": "diagnostics",
            "d8_feasibility_report.py": "diagnostics",
            "d2_1_retrieval_expansion.py": "pipeline",
            "d2_1_5_saturation_analysis.py": "pipeline",
            "d2_4_review_queue.py": "pipeline",
            "d2_4_5_duplicates.py": "pipeline",
            "d2_5_dataset_generation.py": "pipeline",
            "d3_0_dataset_preparation.py": "pipeline",
            "d3_5_gallery_generation.py": "visualization"
        }
        for item in src_dir.iterdir():
            if item.is_file() and item.name in mappings:
                dest = src_dir / mappings[item.name]
                try:
                    shutil.move(str(item), str(dest / item.name))
                except Exception as e:
                    print(e)
                
    # Also move any floating py files
    for item in base_dir.iterdir():
        if item.is_file() and item.suffix == ".py" and item.name != "refactor.py":
            try:
                shutil.move(str(item), str(base_dir / "src/common" / item.name))
            except Exception as e:
                print(e)

if __name__ == "__main__":
    base = Path("c:/Users/arhaa/OneDrive/Handwriting Recognition Few-Shot")
    move_files(base)
    print("Refactoring src complete.")
