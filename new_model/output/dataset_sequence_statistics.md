# FaceForensics++ C23 — Dataset Sequence Indexing Report

> **Dataset Root:** `C:\Users\Shree\Downloads\archive\FaceForensics++_C23`  
> **Status:** Full Dataset Sequence Indexing **COMPLETE**  
> **Leakage Check Result:** `PASS - Zero Leakage (Strict Video-Level Isolation Verified)`

---

## 1. Global Processing Summary

| Metric | Value |
|--------|------:|
| Total Videos Processed | **7,000** |
| Videos Skipped / Corrupt | **0** |
| Total Sampled Frames (@ 5 FPS) | **666,755** |
| Total Face Detections | **666,755** |
| Face Detection Success Rate | **100.00%** |
| **Total Valid Sequences (≥16 faces)** | **56,659** |
| Total Rejected Sequences (<16 faces) | **0** |
| Average Sequences Per Video | **8.09** (min: 0, max: 35) |

---

## 2. Sequence Distribution by Split

| Split Name | Sequence Count | Percentage |
|------------|---------------:|-----------:|
| **Train** | **41,172** | 72.7% |
| **Validation** | **7,161** | 12.6% |
| **Test** | **8,326** | 14.7% |
| **TOTAL** | **56,659** | **100.0%** |

---

## 3. Binary Class Distribution

| Class Label | Binary Code | Sequence Count | Percentage |
|-------------|:-----------:|---------------:|-----------:|
| **REAL** | `0` | **7,878** | 13.9% |
| **FAKE** | `1` | **48,781** | 86.1% |
| **Ratio (REAL : FAKE)** | — | **1 : 6.19** | — |

---

## 4. Per-Category & Per-Split Sequence Matrix

| Category | Type | Train Seqs | Val Seqs | Test Seqs | Total Sequences |
|----------|:----:|-----------:|---------:|----------:|----------------:|
| `original` | **REAL** | 5,676 | 1,042 | 1,160 | **7,878** |
| `Deepfakes` | **FAKE** | 5,674 | 1,042 | 1,160 | **7,876** |
| `Face2Face` | **FAKE** | 5,676 | 1,042 | 1,160 | **7,878** |
| `FaceShifter` | **FAKE** | 5,676 | 1,042 | 1,160 | **7,878** |
| `FaceSwap` | **FAKE** | 4,293 | 789 | 899 | **5,981** |
| `NeuralTextures` | **FAKE** | 4,293 | 789 | 899 | **5,981** |
| `DeepFakeDetection` | **FAKE** | 9,884 | 1,415 | 1,888 | **13,187** |

---

## 5. Output Metadata File Locations

- **Train Sequence Index:** `C:\live_deepfake_detector\new_model\output\train_sequences.csv`
- **Validation Sequence Index:** `C:\live_deepfake_detector\new_model\output\val_sequences.csv`
- **Test Sequence Index:** `C:\live_deepfake_detector\new_model\output\test_sequences.csv`
- **Statistics JSON:** `C:\live_deepfake_detector\new_model\output\dataset_sequence_statistics.json`
- **Statistics Markdown:** `C:\live_deepfake_detector\new_model\output\dataset_sequence_statistics.md`
