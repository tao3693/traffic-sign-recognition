==============================================================
 Traffic Sign Recognition with Deep Learning
 AIT202 Methods and Applications of Deep Learning - Group Project
==============================================================

1. WHAT THE PROGRAM DOES
------------------------
The program recognises 43 classes of German traffic signs from an image.
Two models, both built and trained from scratch by the team:
  * cnn       - our own CNN (1.48 M parameters)
  * myresnet  - our own ResNet-32 implementation (1.86 M parameters)
You can train the models, evaluate them on the official test set, and
classify your own images through a simple GUI or the command line.
Grad-CAM heat-maps show which part of the image the model looked at.

Final results (official GTSRB test set, 12,630 images):
  Model       Test accuracy   Macro-F1   BelgiumTSC (952 images)
  cnn         99.33%          0.9912     88.13%
  myresnet    99.11%          0.9872     92.44%

2. REQUIREMENTS
---------------
  * Python 3.11 to 3.13 (the final models were trained with 3.12 and 3.13)
  * Packages:  pip install -r requirements.txt
  * A GPU is optional (training on CPU works but is slower)
  * GPU: the program uses an NVIDIA GPU automatically if PyTorch was
    installed with CUDA support (see https://pytorch.org/get-started/locally/).
    Mixed precision is enabled by "amp: true" in config.yaml.

3. QUICK START
--------------
Run every command below from this folder (the folder that contains main.py).

  Step 1  Install packages (Python 3.11 to 3.13)
          With an NVIDIA GPU: FIRST install torch and torchvision with CUDA
          using the command from https://pytorch.org/get-started/locally/
          (otherwise pip installs the CPU-only build). Then, for everyone:
            pip install -r requirements.txt
          Requirements include pytest and torch>=2.3. CPU builds work but
          training is slower.
          Check GPU support: python -c "import torch; print(torch.cuda.is_available())"
  Step 2  Download the dataset (about 350 MB, saved in data/)
            python main.py --download
  Step 3  Get the trained models
          Download our final weights and put them in the weights/ folder.
          The files must have exactly these names (rename them if needed):
            weights/best_cnn.pt        (final CNN)
            weights/best_myresnet.pt   (final ResNet-32)
          ResNet-32 weights folder:
          https://drive.google.com/drive/folders/13irnSQBUMSWfQjrP7tLpnBf7F7d4qieD?usp=sharing
          Direct ResNet file:
          https://drive.google.com/file/d/1iwGMVmm6SIyMcMfSeO8r1gePIqLlah_I/view
          CNN weights (best_cnn.pt):
          https://xmueducn-my.sharepoint.com/:u:/g/personal/dsc2409033_xmu_edu_my/IQA6cjFP62KnQZ3aURbn-bXXAWGH83EYRiDdnyDhLTXW2s4?e=kb58vR
          Or train new models yourself (a GPU is recommended). The default
          config trains a GAP CNN or ResNet-14, not the final architectures.
          To follow the recorded final CNN's two-stage recipe, run this single
          command. It trains the Flatten CNN first, then fine-tunes that new
          checkpoint for 5 epochs; it does not need the original weights:
            python -c "from src.train import train; from src.utils import load_config; base=load_config('results/cnn_img48_adam_lr0.001_bs64_flatten_B_deep_bn_do_1209-0022_config.yaml'); checkpoint=train(base); fine=load_config('results/cnn_img48_adam_lr0.0001_bs64_flatten_ft_B_finetune_1209-0158_config.yaml'); fine['init_from']=checkpoint; train(fine)"
          To train ResNet-32 using the recorded final configuration:
            python main.py --train --config results/myresnet_img48_adam_lr0.001_bs64_w32-64-128_b5-5-5_res32_1207-1110_config.yaml --tag res32
          These commands use seed 42 and deterministic=false, as recorded.
          They reproduce the training recipe, not identical scores or weights.
          Each run prints its own checkpoint path; use that path to evaluate.
          To evaluate a newly trained model, use the checkpoint path printed
          by that run rather than the downloaded final weights.
          A new run only replaces weights/best_<model>.pt when it is better
          on the same validation split.
  Step 4  Use the program
            python main.py                         (opens the GUI)
            python main.py --web                   (opens the browser demo)
            python main.py --image my_sign.png     (prediction in terminal)
            python main.py --image my_sign.png --gradcam
            python main.py --image my_sign.png --model myresnet
          Replace my_sign.png with the path of any image of a traffic sign,
          for example a test image downloaded in Step 2:
            python main.py --image data/GTSRB/Final_Test/Images/00000.ppm
          NOTE: the models are trained on images cropped around the sign, so
          use images that are cropped tightly around the sign.
  Step 5  Evaluate on the official test set
            python main.py --evaluate              (uses weights/best_cnn.pt)
            python main.py --evaluate --weights weights/best_cnn.pt
            python main.py --evaluate --weights weights/best_myresnet.pt
          For data/results stored elsewhere, pass --config local.yaml; only
          data_dir and results_dir are overridden during evaluation. Model
          architecture, image size and normalization still come from the weights.

4. PROJECT STRUCTURE
--------------------
  main.py            program entry point (GUI, prediction, training, evaluation)
  config.yaml        all hyper-parameters
  requirements.txt   Python packages
  download_data.py   downloads the GTSRB dataset
  class_mapping.csv  BelgiumTSC -> GTSRB class mapping
  src/dataset.py     data loading, track-based split, augmentation, sampling
  src/models/        cnn.py (baseline + improved CNN), my_resnet.py (our ResNet)
  src/train.py       training loop, loss curves, experiment log
  src/evaluate.py    test accuracy, classification report, confusion matrix
  src/belgium_eval.py  evaluation on the BelgiumTSC test set
  src/gradcam.py     Grad-CAM visualisation
  src/utils.py       config loading, device, seeds, class names
  src/eda.py         dataset statistics and figures
  src/data_analysis.py  dataset audit (class counts, split summary) -> report/role_a/
  src/summary.py     builds the result tables from results/runs/*.json
  src/cnn_experiments.py  runs and summarises all CNN tuning experiments
  src/cnn_layers.py  layer-by-layer output sizes and parameter counts
  src/cnn_gradients.py  gradient size per layer (untrained models, or given weights)
  src/cnn_visualize.py  first-layer filters and feature maps
  src/cnn_report_diagrams.py, src/cnn_report_examples.py  CNN figures
  src/compare_curves.py   overlays learning curves of several runs
  src/compare_models.py   compares the two final models (test, Belgium, speed)
  src/plot_confused_pairs.py  figure of the most confused class pairs
  demo/              browser demo (python main.py --web); server.py + static/
  tests/             automated tests (run: pytest -q)
  results/           experiment logs, test/Belgium reports and figures
                     (runs/, tests/, belgium/; seed_reruns/ = the final settings
                     re-run with seeds 1 and 2, with their logs)
  report/figures/, report/tables/, report/role_a/  figures and tables used in the report
  data/              dataset (created by Step 2)
  weights/           trained model files (Step 3)

5. RUNNING EXPERIMENTS (hyper-parameter tuning)
-----------------------------------------------
  python -m src.cnn_experiments --run      (all CNN tuning runs)
  python -m src.cnn_experiments --finetune (fine-tune the best CNN)
  python -m src.cnn_experiments --report   (summary table + figures)
  python -m src.cnn_layers                 (layer sizes and parameters of the
                                            Week 8 baseline and reference CNN)
  python -m src.cnn_layers --weights weights/best_cnn.pt   (same for the final CNN)
  python -m src.train --cnn_variant baseline
  python -m src.train --lr 0.01
  python -m src.train --augment false --tag noaug
  python -m src.train --model myresnet --resnet_blocks 3,3,3
  python -m src.train --model myresnet --resnet_blocks 3,3,3 --residual false
Every run saves results/runs/<experiment>.json and updates the table
results/experiments.csv (rebuild it with: python -m src.summary).
The experiment name encodes the settings and the start time, so runs
never overwrite each other.

6. DATASET
----------
German Traffic Sign Recognition Benchmark (GTSRB)
https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html
J. Stallkamp et al., Neural Networks 32, pp. 323-332, 2012.

7. EXTRA TEST SET: BELGIUMTSC
-----------------------------
The final models were also tested on Belgian traffic signs
(20 classes shared with GTSRB, 952 images; mapping in class_mapping.csv).
  python -m src.belgium_eval --weights weights/best_cnn.pt
  python -m src.belgium_eval --weights weights/best_myresnet.pt
The Belgian archive is downloaded automatically when needed.
Official release: https://btsd.ethz.ch/shareddata/

8. DATA PREPROCESSING NOTES
---------------------------
The normalize=gtsrb option keeps the constants used to train existing weights.
Their original derivation was not recorded. Measured training-split ROI statistics
differ; changing the constants would require retraining, so they are kept here.
C23 (goods vehicles prohibited) is an approximate mapping to GTSRB class 16:
the Belgian sign does not specify the German 3.5t threshold. The mapped test
set includes its 3 images. The label correspondences are in class_mapping.csv.
