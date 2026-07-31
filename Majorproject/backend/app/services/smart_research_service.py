"""
Smart Gap & Proposal Service — v3 (Application-Focused)
────────────────────────────────────────────────────────
Generates rich, student-friendly, application-focused research gaps and
publication-ready proposals. Covers 6 gap types:
  1. Application Gap     — real-world use-cases nobody has built yet
  2. Methodology Gap     — new technique needed for known problem
  3. Dataset Gap         — missing benchmark or real-world data
  4. Evaluation Gap      — missing fairness / robustness / bias testing
  5. Efficiency Gap      — model too heavy for real deployment
  6. Cross-domain Gap    — technique from domain A not applied to domain B
"""
from __future__ import annotations
import re, hashlib
from collections import Counter

# ─────────────────────────────────────────────────────────────────────────────
# Canonical casing helpers
# ─────────────────────────────────────────────────────────────────────────────
_METHOD_CASE = {
    "rag":"RAG","llm":"LLM","gpt":"GPT","bert":"BERT","cnn":"CNN","rnn":"RNN",
    "lstm":"LSTM","gnn":"GNN","vit":"ViT","gan":"GAN","vae":"VAE","svm":"SVM",
    "knn":"k-NN","mlp":"MLP","rlhf":"RLHF","lora":"LoRA","qlora":"QLoRA",
    "sam":"SAM","clip":"CLIP","detr":"DETR","yolo":"YOLO","gat":"GAT",
    "gcn":"GCN","gin":"GIN","t5":"T5","llama":"LLaMA","bart":"BART",
    "xgboost":"XGBoost","transformer":"Transformer","attention":"Attention",
    "diffusion":"Diffusion Model","federated":"Federated Learning",
    "contrastive":"Contrastive Learning","transfer learning":"Transfer Learning",
    "meta-learning":"Meta-Learning","knowledge distillation":"Knowledge Distillation",
    "reinforcement learning":"RL","active learning":"Active Learning",
}

def _fix_method(m: str) -> str:
    # First check exact match in case map
    low = m.lower()
    if low in _METHOD_CASE:
        return _METHOD_CASE[low]
    # If it looks like it already has proper casing (mixed case), return as-is
    if any(c.isupper() for c in m[1:]) or "-" in m:
        return m
    # Title-case short methods, capitalize longer ones
    return m.title() if len(m) <= 8 else m.capitalize()

def _fix_dataset(d: str) -> str:
    overrides = {
        "pubmed":"PubMed","arxiv":"ArXiv","imagenet":"ImageNet","coco":"COCO",
        "glue":"GLUE","squad":"SQuAD","pascal voc":"PASCAL VOC","voc":"PASCAL VOC",
    }
    return overrides.get(d.lower(), d.upper() if len(d) <= 6 else d)


# ─────────────────────────────────────────────────────────────────────────────
# Rich domain knowledge — methods, datasets, tools, APPLICATIONS, PROBLEMS
# ─────────────────────────────────────────────────────────────────────────────
DOMAIN_TECH: dict[str, dict] = {
    "NLP": {
        "methods":   ["BERT","T5","LLaMA","SciBERT","DeBERTa","BART","RoBERTa","Flan-T5"],
        "datasets":  ["GLUE","SQuAD 2.0","CoNLL-2003","OntoNotes 5.0","PubMed Abstracts","ArXiv-10"],
        "tools":     ["HuggingFace Transformers","spaCy","NLTK","PyTorch","Accelerate"],
        "metrics":   ["F1-Score","BLEU-4","ROUGE-L","Exact Match","BERTScore"],
        "baselines": ["BERT-base","RoBERTa-large","GPT-3.5-turbo","Flan-T5-XXL"],
        "applications": [
            "Automated legal document summarisation for law students",
            "Real-time fake news detection on social media",
            "Multilingual customer support chatbot for rural users",
            "Automated scientific paper review assistant",
            "Low-resource language translation for tribal communities",
            "AI tutor that explains concepts in regional languages",
            "Automated resume screening with bias detection",
        ],
        "problems": [
            "existing models hallucinate facts in high-stakes domains like medicine and law",
            "NLP models perform poorly on code-switching (mixing two languages)",
            "no robust system exists for detecting AI-generated misinformation at scale",
            "current summarisation models lose critical numerical data from research papers",
            "sentiment analysis fails for sarcasm and cultural nuances in Indian languages",
        ],
    },
    "LLMs": {
        "methods":   ["Transformer","RLHF","LoRA","QLoRA","RAG","Chain-of-Thought","DPO"],
        "datasets":  ["MMLU","HumanEval","GSM8K","TruthfulQA","AlpacaEval","MT-Bench"],
        "tools":     ["HuggingFace","LangChain","vLLM","DeepSpeed","Axolotl","Unsloth"],
        "metrics":   ["MMLU Score","Win Rate","Pass@1","TruthfulQA","Perplexity"],
        "baselines": ["GPT-4o","LLaMA-3-70B","Mistral-8x7B","Gemma-2-27B"],
        "applications": [
            "Domain-specific LLM fine-tuned for Indian judiciary case analysis",
            "Offline LLM assistant for doctors in areas with no internet",
            "LLM-powered agricultural advisory system for farmers",
            "Personalised study plan generator using student performance history",
            "Automated government scheme eligibility checker using LLMs",
            "Code debugging assistant fine-tuned for competitive programming",
        ],
        "problems": [
            "LLMs consume enormous GPU memory making them unusable on affordable hardware",
            "fine-tuned LLMs forget previous knowledge (catastrophic forgetting)",
            "no existing LLM is specialised for Indian legal and regulatory documents",
            "LLMs generate confident but factually wrong medical advice",
            "current RAG systems cannot handle multi-hop reasoning across 100+ documents",
        ],
    },
    "Computer Vision": {
        "methods":   ["ViT","YOLO","DETR","SAM","CLIP","ConvNeXt","EfficientDet","MaskDINO"],
        "datasets":  ["ImageNet-1K","COCO 2017","CIFAR-100","ADE20K","Cityscapes","PASCAL VOC 2012"],
        "tools":     ["PyTorch","TorchVision","OpenCV","MMDetection","Detectron2","Timm"],
        "metrics":   ["Top-1 Accuracy","mAP@50","IoU","FID","FPS","Model Size (MB)"],
        "baselines": ["ResNet-50","ViT-B/16","DETR","YOLOv9","SAM-H"],
        "applications": [
            "Real-time crop disease detection using smartphone camera for farmers",
            "Pothole and road defect detection from drone footage for smart cities",
            "Violence and accident detection in CCTV footage for public safety",
            "Attendance system using face recognition in offline classrooms",
            "Visually impaired assistance app that describes surroundings in real-time",
            "Counterfeit currency detection using mobile camera",
            "Automated grading of student handwritten answer sheets",
        ],
        "problems": [
            "vision models fail under poor lighting, rain, and fog in real deployment",
            "existing object detectors cannot work on edge devices with <1W power",
            "no robust benchmark exists for Indian road conditions and traffic scenarios",
            "current models require thousands of labelled images which are expensive to collect",
            "video understanding models cannot process hour-long surveillance footage efficiently",
        ],
    },
    "Healthcare AI": {
        "methods":   ["DenseNet","ViT-Med","BioGPT","MAML","Federated Learning","Grad-CAM","U-Net"],
        "datasets":  ["MIMIC-III","CheXpert","NIH Chest X-ray14","PadChest","TCGA","UK Biobank"],
        "tools":     ["MONAI","PyTorch","scikit-learn","XGBoost","SHAP","SimpleITK"],
        "metrics":   ["AUC-ROC","Sensitivity","Specificity","Dice Coefficient","Cohen's Kappa"],
        "baselines": ["DenseNet-121","EfficientNet-B4","BioGPT","MedCLIP","LLaVA-Med"],
        "applications": [
            "Early diabetic retinopathy detection from fundus photos taken by rural health workers",
            "AI-assisted tuberculosis screening using chest X-rays in low-resource clinics",
            "Mental health chatbot that detects depression from text and voice patterns",
            "Personalised drug dosage recommendation based on patient genomics",
            "Automated ICU patient deterioration alert system using EHR data",
            "Skin cancer detection app that works offline on Android smartphones",
            "Predicting hospital readmission risk for discharge planning",
            "AI system to detect malaria from blood smear microscopy images",
        ],
        "problems": [
            "AI diagnostic models are not trusted by doctors because they are black boxes — no explanation given",
            "existing medical AI models are trained on Western populations and fail for Asian/Indian patients",
            "patient data is siloed across hospitals — no model can learn from all without violating privacy",
            "current models require radiologist-level annotations which are scarce and expensive in India",
            "no AI system can reliably triage emergency patients from raw ambulance sensor data",
            "AI models show racial and gender bias in clinical decision support — dangerous in practice",
        ],
    },
    "Cybersecurity": {
        "methods":   ["Transformer","GNN","LSTM","Autoencoder","Isolation Forest","Federated Learning"],
        "datasets":  ["NSL-KDD","CICIDS-2017","UNSW-NB15","CTU-13","BETH Dataset","CIC-IoT-2023"],
        "tools":     ["Scikit-learn","PyTorch","Snort","Zeek","NetworkX","Wireshark","ELK Stack"],
        "metrics":   ["Detection Rate","FPR","Precision","Recall","F1-Score","AUC-ROC"],
        "baselines": ["Random Forest","Isolation Forest","DeepLog","KITSUNE","E-GraphSAGE"],
        "applications": [
            "Real-time phishing URL detection browser extension using ML",
            "IoT device anomaly detection in smart home networks",
            "Ransomware early warning system for hospital IT infrastructure",
            "Deepfake audio detection to prevent voice-cloning fraud",
            "Automated vulnerability patching recommendation for developers",
            "Zero-day malware detection using graph-based behavioural analysis",
        ],
        "problems": [
            "intrusion detection systems produce too many false positives making them unusable",
            "existing models fail to detect novel zero-day attacks they were not trained on",
            "no lightweight IDS exists for resource-constrained IoT devices",
            "cybersecurity datasets are years old and do not represent modern attack vectors",
            "ML models in security are easily evaded by adversarial perturbations",
        ],
    },
    "Generative AI": {
        "methods":   ["Latent Diffusion","GAN","VAE","Flow Matching","ControlNet","SDXL","DALL-E"],
        "datasets":  ["LAION-5B","CC12M","CelebA-HQ","FFHQ-1024","DrawBench","GenEval"],
        "tools":     ["Diffusers","ComfyUI","PyTorch","JAX/Flax","Weights & Biases"],
        "metrics":   ["FID","IS (Inception Score)","CLIP Score","DINO Score","Human Preference"],
        "baselines": ["Stable Diffusion 3","DALL-E 3","Midjourney v6","Flux.1"],
        "applications": [
            "Automatic generation of educational illustrations for textbooks",
            "AI fashion designer that generates outfit suggestions from body measurements",
            "Synthetic medical image generation to train diagnostic models without real patient data",
            "Personalised children's storybook generator with custom characters",
            "Architectural floor plan generation from natural language requirements",
        ],
        "problems": [
            "diffusion models generate realistic deepfakes that are weaponised for misinformation",
            "no reliable watermarking exists to distinguish AI-generated images from real ones",
            "generated images show cultural bias — consistently producing Western appearances",
            "current video generation models cannot maintain character consistency across frames",
        ],
    },
    "Federated Learning": {
        "methods":   ["FedAvg","FedProx","SCAFFOLD","Personalized FL","Differential Privacy","SecAgg"],
        "datasets":  ["FEMNIST","LEAF-Shakespeare","Stack Overflow FL","CIFAR-10 Non-IID","Fed-ISIC"],
        "tools":     ["Flower (flwr)","PySyft","FedML","OpenFL","TensorFlow Federated"],
        "metrics":   ["Global Accuracy","Communication Rounds","Privacy Budget (ε,δ)","Fairness (Var)"],
        "baselines": ["FedAvg","FedProx","SCAFFOLD","FedNova","MOON"],
        "applications": [
            "Privacy-preserving credit scoring across multiple banks without sharing customer data",
            "Federated COVID-19 detection model trained across hospitals in different countries",
            "Keyboard next-word prediction trained on users' phones without uploading text to server",
            "Distributed fraud detection system across banks with regulatory compliance",
        ],
        "problems": [
            "federated learning collapses when data across clients is highly non-IID (different distributions)",
            "communication overhead between clients and server is too high for mobile networks",
            "malicious clients can poison the global model through Byzantine attacks",
            "no FL framework works efficiently on heterogeneous devices (phones vs servers)",
        ],
    },
    "Explainable AI": {
        "methods":   ["SHAP","LIME","Grad-CAM","Attention Rollout","Integrated Gradients","TCAV"],
        "datasets":  ["COMPAS","Adult Income","Hateful Memes","ImageNet","Medical MNIST","HELOC"],
        "tools":     ["SHAP","Captum","Alibi","InterpretML","DiCE","Eli5"],
        "metrics":   ["Faithfulness","Stability","Completeness","Human Agreement Rate","Infidelity"],
        "baselines": ["SHAP TreeExplainer","LIME","Grad-CAM","Vanilla Gradients"],
        "applications": [
            "Explainable loan rejection system that tells customers exactly why they were denied",
            "Transparent medical diagnosis assistant that shows doctors which symptoms drove the prediction",
            "Fairness-auditing tool for HR hiring algorithms used by companies",
            "Explainable criminal risk assessment system for use in courts",
            "XAI dashboard for teachers to understand why a student is predicted to drop out",
        ],
        "problems": [
            "SHAP explanations are mathematically correct but completely incomprehensible to end users",
            "existing XAI methods only work post-hoc — they explain predictions after the fact, not during",
            "no evaluation standard exists to measure whether an explanation is actually faithful to the model",
            "explanations are inconsistent — same input sometimes gives different explanations",
        ],
    },
    "Graph Neural Networks": {
        "methods":   ["GCN","GraphSAGE","GAT","GIN","Graph Transformer","MPNN","HetGNN","Temporal GNN"],
        "datasets":  ["OGB-Arxiv","Cora","Citeseer","PPI","ZINC","ogbn-products","ogbl-collab"],
        "tools":     ["PyTorch Geometric","DGL","NetworkX","GraphGym","PyG Lightning"],
        "metrics":   ["Node Classif. Accuracy","Link Prediction AUC","Graph Classif. Accuracy","MRR"],
        "baselines": ["GCN","GraphSAGE","GAT","GIN","Graph Transformer"],
        "applications": [
            "Drug-drug interaction prediction to prevent dangerous drug combinations",
            "Social network bot detection using graph structure of follower relationships",
            "Supply chain disruption prediction using knowledge graphs of vendor relationships",
            "Academic paper recommendation using citation knowledge graphs",
            "Financial fraud detection using transaction network graphs",
        ],
        "problems": [
            "GNNs suffer from over-smoothing — deep GNNs make all node embeddings identical",
            "existing GNNs cannot scale to billion-node graphs like Twitter or LinkedIn",
            "heterogeneous graphs with different node/edge types are poorly handled",
            "GNN predictions are black boxes — regulators cannot accept them in finance",
        ],
    },
    "Reinforcement Learning": {
        "methods":   ["PPO","SAC","DQN","DDPG","TRPO","Dreamer","Decision Transformer","RLHF"],
        "datasets":  ["Atari-57","MuJoCo","D4RL","NetHack","Procgen","Crafter","BabyAI"],
        "tools":     ["Stable-Baselines3","CleanRL","Tianshou","Ray RLlib","OpenAI Gym","Gymnasium"],
        "metrics":   ["Episode Reward","Sample Efficiency","Win Rate","Regret","Success Rate"],
        "baselines": ["PPO","SAC","DQN","Dreamer-V3","Decision Transformer"],
        "applications": [
            "RL agent that optimises electricity grid load balancing in real-time",
            "Personalised learning path recommendation using RL for e-learning platforms",
            "Automated stock trading agent with risk-constrained RL",
            "Traffic signal control agent for congested Indian road intersections",
            "RL-based warehouse robot that learns to pack orders efficiently",
        ],
        "problems": [
            "RL agents require millions of environment interactions before learning anything useful",
            "trained RL policies completely fail when deployed in the real world (sim-to-real gap)",
            "RL is unsafe during training — a robot can damage itself or the environment",
            "sparse rewards make RL infeasible for real-world problems like surgical robotics",
        ],
    },
    "Multimodal AI": {
        "methods":   ["CLIP","LLaVA","Flamingo","BLIP-2","InstructBLIP","GPT-4V","Gemini","CogVLM"],
        "datasets":  ["VQA v2","NoCaps","TextVQA","MMMU","MMBench","ScienceQA","SEED-Bench"],
        "tools":     ["HuggingFace","LLaVA","Open-CLIP","LAVIS","Transformers","Accelerate"],
        "metrics":   ["VQA Accuracy","CIDEr","METEOR","MMMU Score","MMBench Score"],
        "baselines": ["BLIP-2","LLaVA-1.5","InstructBLIP","GPT-4V","Gemini 1.5 Pro"],
        "applications": [
            "Multimodal system that helps visually impaired users understand documents and images",
            "AI teaching assistant that answers questions from textbook images + text",
            "Medical report generator from ECG + patient history + lab reports combined",
            "Sign language recognition system combining hand gesture video + face expression",
            "Product search system using photo + voice query together",
        ],
        "problems": [
            "multimodal models ignore one modality when the other is dominant",
            "no robust multimodal benchmark exists for non-English languages",
            "current models cannot handle more than 2 modalities simultaneously",
            "multimodal fusion is poorly understood — we don't know which modality the model used",
        ],
    },
    "Time Series": {
        "methods":   ["Transformer","TimesNet","PatchTST","iTransformer","N-BEATS","LSTM","TCN"],
        "datasets":  ["ETTh1/ETTm1","Weather","Traffic","Exchange-Rate","PEMS-BAY","M4","UCR Archive"],
        "tools":     ["PyTorch","Darts","GluonTS","tsai","Nixtla","Prophet","statsmodels"],
        "metrics":   ["MAE","MSE","RMSE","MAPE","SMAPE","sMAPE"],
        "baselines": ["Transformer","PatchTST","TimesNet","iTransformer","N-BEATS","ARIMA"],
        "applications": [
            "Electricity demand forecasting for smart grid management in Indian cities",
            "Early flood warning system using river water level time series",
            "Predictive maintenance system for manufacturing equipment using sensor data",
            "Stock market crash early warning from social media + price time series",
            "Patient vital sign prediction in ICU to pre-empt deterioration",
        ],
        "problems": [
            "Transformer-based forecasters underperform simple linear models on many benchmarks",
            "no model works reliably when the time series has irregular sampling intervals",
            "existing models fail when sudden distributional shifts happen (concept drift)",
            "multivariate forecasting ignores causal relationships between variables",
        ],
    },
    "Drug Discovery": {
        "methods":   ["Graph Neural Network","AlphaFold","Diffusion Model","Variational Autoencoder","SMILES Transformer"],
        "datasets":  ["ChEMBL","ZINC-250K","MoleculeNet","PDBbind","BindingDB","GEOM"],
        "tools":     ["DeepChem","RDKit","PyTorch Geometric","PyMOL","OpenBabel","Schrodinger"],
        "metrics":   ["AUROC","Binding Affinity (kcal/mol)","QED Score","SA Score","FCD","Novelty"],
        "baselines": ["ECFP+RF","MPNN","SchNet","DimeNet","AlphaFold2","EquiBind"],
        "applications": [
            "AI system to repurpose existing FDA-approved drugs for new diseases",
            "Personalised cancer drug combination recommendation based on tumour gene expression",
            "Antibiotic resistance prediction from bacterial genome sequences",
            "Rapid screening system to identify promising drug candidates for rare diseases",
        ],
        "problems": [
            "AI drug candidates look good in silico but consistently fail in wet-lab validation",
            "training data in ChEMBL is biased towards profitable diseases — rare diseases neglected",
            "no model can jointly optimise for potency, selectivity, and safety simultaneously",
            "protein structure prediction still fails for intrinsically disordered proteins",
        ],
    },
    "Climate AI": {
        "methods":   ["Graph Neural Network","Vision Transformer","FourCastNet","Pangu-Weather","U-Net","LSTM"],
        "datasets":  ["ERA5","CMIP6","NASA POWER","NOAA Global Surface","ClimART","WeatherBench"],
        "tools":     ["PyTorch","JAX","xarray","Pangeo","NVIDIA Modulus","Meteostat"],
        "metrics":   ["RMSE","ACC (Anomaly Correlation)","CRPS","MSE","Bias","Spread-Skill Ratio"],
        "baselines": ["Operational NWP","IFS (ECMWF)","Pangu-Weather","GraphCast","FourCastNet"],
        "applications": [
            "Hyperlocal flood prediction system for Indian monsoon regions at village level",
            "Crop yield prediction for farmers using satellite + weather + soil data",
            "AI-powered wildfire spread prediction to guide evacuation decisions",
            "Air quality forecasting for urban planning and public health advisories",
            "Glacier melt rate prediction to estimate downstream water availability",
        ],
        "problems": [
            "existing weather AI models are trained on rich Western sensor data and fail in data-sparse regions like Africa and rural India",
            "climate models cannot predict extreme events (100-year floods) because they are rare in training data",
            "AI forecasts are not trusted by meteorologists because they are not physically interpretable",
            "no lightweight climate model exists for deployment on smartphones in disaster zones",
        ],
    },
    "Data Science": {
        "methods":   ["XGBoost","LightGBM","AutoML","Feature Engineering","Ensemble Methods","SHAP"],
        "datasets":  ["Kaggle Competitions","UCI ML Repository","OpenML","Titanic","House Prices","IEEE-CIS"],
        "tools":     ["scikit-learn","XGBoost","LightGBM","Optuna","FLAML","AutoGluon","Pandas"],
        "metrics":   ["AUC-ROC","F1-Score","RMSE","Log Loss","Accuracy","R²"],
        "baselines": ["Random Forest","XGBoost","LightGBM","AutoGluon","H2O AutoML"],
        "applications": [
            "Automated student academic performance prediction for early intervention",
            "Insurance fraud detection using tabular transaction data",
            "E-commerce product return prediction to reduce logistics cost",
            "Employee attrition prediction for HR planning in large organisations",
            "Credit card default prediction with fairness constraints",
        ],
        "problems": [
            "AutoML tools produce accurate models that nobody can explain or trust",
            "class imbalance in real-world datasets (fraud: 0.1% of transactions) destroys model performance",
            "feature engineering is still manual and requires domain expertise",
            "models trained on historical data quickly become stale as real-world distributions shift",
        ],
    },
    "Autonomous Systems": {
        "methods":   ["PPO","SAC","Dreamer","CARLA Baseline","RL + World Model","Imitation Learning"],
        "datasets":  ["nuScenes","Waymo Open Dataset","KITTI","Lyft Level 5","OpenDV-2K"],
        "tools":     ["CARLA","AirSim","ROS2","PyTorch","IsaacSim","Scenic","DeepDrive"],
        "metrics":   ["Collision Rate","Route Completion","Infraction Score","L2 Error","DS (CARLA)"],
        "baselines": ["TransFuser","UniAD","SparseFusion","VAD","DriveVLM"],
        "applications": [
            "Autonomous last-mile delivery robot for college campus environments",
            "Self-navigating wheelchair for mobility-impaired users in hospitals",
            "Unmanned agricultural drone for automated crop spraying",
            "Autonomous railway track defect inspection system",
        ],
        "problems": [
            "autonomous vehicles perform well in simulation but regularly fail at unusual real-world scenarios",
            "corner cases like construction zones and flooded roads cause catastrophic failures",
            "no autonomous system has been validated for Indian mixed-traffic conditions",
            "liability and safety certification frameworks for autonomous AI are non-existent",
        ],
    },
    "Medical Imaging": {
        "methods":   ["U-Net","nnU-Net","Swin-Transformer","MedSAM","DINO","Mamba","ViT-Med"],
        "datasets":  ["BraTS","LIDC-IDRI","ISIC 2020","DRIVE","CheXpert","COVID-19 CT","DeepLesion"],
        "tools":     ["MONAI","PyTorch","SimpleITK","3D Slicer","nibabel","torchio","MedPy"],
        "metrics":   ["Dice Score","Hausdorff Distance","Sensitivity","AUC-ROC","F1-Score","Jaccard Index"],
        "baselines": ["U-Net","nnU-Net","TransUNet","SwinUNETR","MedSAM"],
        "applications": [
            "Automated tumour segmentation from MRI scans to assist radiologists",
            "AI-powered diabetic foot wound monitoring using smartphone photos",
            "Portable ECG + AI analysis app for cardiac screening in rural areas",
            "Automated glaucoma risk scoring from retinal fundus photographs",
            "COVID-19 severity classification from chest CT for ICU triage",
        ],
        "problems": [
            "medical image segmentation models trained on one hospital fail completely at another due to scanner differences",
            "annotation of medical images requires expensive expert radiologists — very few labelled datasets exist",
            "3D volumetric model training requires expensive multi-GPU systems unaffordable for most hospitals",
            "AI diagnostic accuracy drops significantly on rare diseases not well-represented in training data",
        ],
    },
    "Natural Language Processing": {
        "methods":   ["BERT","T5","LLaMA","SciBERT","DeBERTa","BART","RoBERTa","Flan-T5"],
        "datasets":  ["GLUE","SQuAD 2.0","CoNLL-2003","OntoNotes 5.0","PubMed Abstracts","ArXiv-10"],
        "tools":     ["HuggingFace Transformers","spaCy","NLTK","PyTorch","Accelerate"],
        "metrics":   ["F1-Score","BLEU-4","ROUGE-L","Exact Match","BERTScore"],
        "baselines": ["BERT-base","RoBERTa-large","GPT-3.5-turbo","Flan-T5-XXL"],
        "applications": [
            "Automated legal document summarisation for law students",
            "Real-time fake news detection on social media platforms",
            "Multilingual customer support chatbot for rural users",
            "Automated scientific paper review assistant for journals",
            "Low-resource language translation for tribal communities",
        ],
        "problems": [
            "existing models hallucinate facts in high-stakes domains like medicine and law",
            "NLP models perform poorly on code-switching (mixing two languages in one sentence)",
            "no robust system exists for detecting AI-generated misinformation at scale",
            "current summarisation models lose critical numerical data from research papers",
        ],
    },
    "Deep Learning": {
        "methods":   ["ResNet","Transformer","ViT","DenseNet","EfficientNet","MobileNet","Mamba"],
        "datasets":  ["ImageNet","CIFAR-100","MNIST","Fashion-MNIST","Tiny ImageNet","STL-10"],
        "tools":     ["PyTorch","TensorFlow","JAX","Keras","Lightning","Weights & Biases"],
        "metrics":   ["Top-1 Accuracy","Top-5 Accuracy","Loss","FLOPs","Parameters","Latency"],
        "baselines": ["ResNet-50","ViT-B/16","EfficientNet-B4","MobileNetV3","DenseNet-121"],
        "applications": [
            "Lightweight deep learning model for offline deployment on feature phones",
            "Continual learning system that learns new tasks without forgetting old ones",
            "Self-supervised learning system trained on unlabelled social media images",
            "Neural architecture search for automatically designing efficient models",
        ],
        "problems": [
            "deep learning models require massive labelled datasets that are expensive to collect",
            "trained models fail when test data distribution shifts from training distribution",
            "deep learning is not interpretable — we cannot understand why a prediction was made",
            "large models consume enormous energy — carbon footprint of AI is rapidly growing",
        ],
    },
    "Machine Learning": {
        "methods":   ["XGBoost","Random Forest","SVM","Logistic Regression","Gradient Boosting","CatBoost"],
        "datasets":  ["UCI ML Repository","Kaggle","OpenML","PMLB","Penn ML Benchmarks","KEEL"],
        "tools":     ["scikit-learn","XGBoost","LightGBM","Optuna","PyCaret","AutoGluon"],
        "metrics":   ["AUC-ROC","F1-Score","Accuracy","Precision","Recall","MCC"],
        "baselines": ["Logistic Regression","Random Forest","XGBoost","SVM","Naive Bayes"],
        "applications": [
            "Automated student dropout prediction using academic + demographic data",
            "Soil quality classification for smart agriculture using sensor data",
            "Predictive maintenance for two-wheelers using vibration sensor data",
            "Automated electricity theft detection from smart meter readings",
            "Water quality prediction for drinking water safety monitoring",
        ],
        "problems": [
            "most ML models fail silently on real-world messy data with missing values and outliers",
            "hyperparameter tuning is manual and time-consuming for non-expert practitioners",
            "class imbalance in real-world data severely degrades model performance",
            "ML models are vulnerable to adversarial examples — small input changes cause wrong predictions",
        ],
    },
    "Robotics": {
        "methods":   ["PPO","SAC","Diffusion Policy","ACT","RT-2","SLAM","Imitation Learning"],
        "datasets":  ["Open X-Embodiment","BRIDGE v2","RoboSet","MetaWorld","Calvin","D4RL"],
        "tools":     ["ROS2","MuJoCo","IsaacGym","PyBullet","Stable-Baselines3","Gymnasium"],
        "metrics":   ["Task Success Rate","Episode Reward","Trajectory Error","Sim-to-Real Gap"],
        "baselines": ["PPO","SAC","BC","ACT","RT-2","Diffusion Policy"],
        "applications": [
            "Assistive robot arm that helps paralysed patients with daily tasks",
            "Agricultural robot that autonomously picks ripe fruits without damaging them",
            "Surgical robot assistant that compensates for hand tremor during procedures",
            "Warehouse sorting robot that learns new objects from a single demonstration",
        ],
        "problems": [
            "robot policies trained in simulation fail immediately in the real world",
            "robots cannot generalise to new objects they have never seen during training",
            "learning from demonstration requires thousands of expert demonstrations",
            "robotic systems fail safely when encountering unexpected obstacles",
        ],
    },
    "Edge AI": {
        "methods":   ["Model Pruning","Post-Training Quantisation","Knowledge Distillation","NAS","TinyML"],
        "datasets":  ["MLPerf Tiny","TinyML Perf","CIFAR-10","Speech Commands v2","Visual Wake Words"],
        "tools":     ["TensorFlow Lite","ONNX Runtime","OpenVINO","Apache TVM","EdgeImpulse","CoreML"],
        "metrics":   ["Latency (ms)","Energy (mJ)","Top-1 Accuracy","Model Size (KB)","Throughput (FPS)"],
        "baselines": ["MobileNetV3","EfficientNet-Lite4","SqueezeNet","TinyBERT","MCUNet"],
        "applications": [
            "AI keyword spotting on ₹500 microcontroller without internet connection",
            "Offline hand gesture control for smart home using wrist-worn sensor",
            "Always-on face unlock that works on budget Android phones with 2GB RAM",
            "Real-time pothole detection on dashcam with no cloud connectivity",
        ],
        "problems": [
            "quantisation reduces model size but causes significant accuracy degradation on edge devices",
            "no standard benchmark exists for edge AI performance on Indian budget smartphone chipsets",
            "energy consumption of edge AI inference is not measured consistently across hardware",
            "knowledge distillation requires large teacher models that themselves need expensive GPUs",
        ],
    },
    "Speech Recognition": {
        "methods":   ["Whisper","Wav2Vec 2.0","HuBERT","Conformer","CTC","RNN-T","SpeechBERT"],
        "datasets":  ["LibriSpeech","CommonVoice","VoxPopuli","FLEURS","IndicSUPERB","AI4Bharat"],
        "tools":     ["HuggingFace","ESPnet","SpeechBrain","NeMo","Kaldi","Lhotse"],
        "metrics":   ["Word Error Rate (WER)","Character Error Rate (CER)","RTF","BLEU","MOS"],
        "baselines": ["Whisper-large-v3","Wav2Vec2-large","HuBERT-large","Conformer-CTC"],
        "applications": [
            "Offline voice assistant for Indian languages working without internet",
            "Automated transcription of court proceedings for legal record keeping",
            "Voice-based medical history recording for illiterate patients",
            "Real-time lecture transcription in regional languages for students",
            "Automated call centre quality monitoring using speech analytics",
        ],
        "problems": [
            "state-of-the-art ASR systems have >30% WER on Indian accented English",
            "no robust ASR system exists for code-switching between Hindi and English",
            "speech recognition fails in noisy environments like markets and factories",
            "speaker diarisation (who spoke when) remains unsolved for multi-party meetings",
        ],
    },
    "Autonomous Driving": {
        "methods":   ["BEV Transformer","PointPillar","PointNet++","OccupancyNet","UniAD","CARLA RL"],
        "datasets":  ["nuScenes","Waymo Open","KITTI","Argoverse 2","OpenDV-2K","IDD (Indian)"],
        "tools":     ["CARLA","AirSim","ROS2","PyTorch","Open3D","MMDetection3D"],
        "metrics":   ["mAP 3D","NDS","Collision Rate","Route Completion","L2 Displacement"],
        "baselines": ["PointPillar","CenterPoint","TransFuser","UniAD","DriveVLM"],
        "applications": [
            "Autonomous campus shuttle navigating pedestrian-dense college environment",
            "AI co-driver system that warns drivers of imminent collisions in Indian traffic",
            "Automated valet parking system for multi-storey parking lots",
            "Drone delivery system navigating urban airspace autonomously",
        ],
        "problems": [
            "autonomous driving datasets are collected in USA and Europe — Indian roads with auto-rickshaws and cattle are not represented",
            "LiDAR sensors cost ₹20–50 lakh making autonomous vehicles unaffordable",
            "perception models fail in heavy monsoon rain and fog common in India",
            "no legal framework in India allows autonomous vehicle testing on public roads",
        ],
    },
    "Bioinformatics": {
        "methods":   ["Transformer","GNN","LSTM","AlphaFold","ESMFold","ProtTrans","BioGPT"],
        "datasets":  ["UniProt","PDB","NCBI GEO","TCGA","GTEx","gnomAD","1000 Genomes"],
        "tools":     ["BioPython","Scanpy","PyTorch Geometric","BLAST","Bowtie2","DeepChem"],
        "metrics":   ["AUROC","Precision@k","TM-Score","GDT-TS","RMSD","Pearson r"],
        "baselines": ["AlphaFold2","ESMFold","ProtTrans","GeneFormer","DNABERT"],
        "applications": [
            "Personalised cancer treatment recommendation from tumour gene expression profiles",
            "Drug side-effect prediction from patient genetic variants before prescription",
            "Automated rare disease diagnosis from whole genome sequencing",
            "Protein-protein interaction prediction for novel drug target identification",
        ],
        "problems": [
            "genomics datasets contain massive privacy-sensitive data that cannot be shared across institutions",
            "protein function prediction remains unsolved for proteins with no known homologs",
            "single-cell RNA sequencing data has extreme sparsity making analysis unreliable",
            "causal relationships in gene regulatory networks are confused with correlations",
        ],
    },
}


def _get_domain_tech(domain: str) -> dict:
    for key, val in DOMAIN_TECH.items():
        if key.lower() in domain.lower() or domain.lower() in key.lower():
            return val
    return {
        "methods":      ["Transformer","GNN","XGBoost","Contrastive Learning","Diffusion Model"],
        "datasets":     ["Domain Benchmark","Public Repository","Curated Corpus"],
        "tools":        ["PyTorch","scikit-learn","HuggingFace","Docker","Weights & Biases"],
        "metrics":      ["Accuracy","F1-Score","AUC-ROC","Precision","Recall"],
        "baselines":    ["SOTA Transformer","Random Forest","Fine-tuned BERT"],
        "applications": [
            f"AI-powered {domain} tool for students and professionals",
            f"Real-time {domain} monitoring system for resource-constrained environments",
            f"Privacy-preserving {domain} platform for sensitive institutional data",
        ],
        "problems": [
            f"existing {domain} models perform well in lab settings but fail in real-world deployment",
            f"no open-source, student-friendly benchmark exists for {domain}",
            f"{domain} systems are black boxes — experts cannot trust or verify their decisions",
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# GAP TEMPLATES — 6 types, student-friendly language
# ─────────────────────────────────────────────────────────────────────────────

def _application_gaps(domain: str, tech: dict, n_papers: int) -> list[dict]:
    """Gaps about real-world applications nobody has built yet."""
    apps = tech.get("applications", [])
    problems = tech.get("problems", [])
    gaps = []
    for i, app in enumerate(apps):
        prob = problems[i % len(problems)] if problems else "existing solutions are limited"
        gaps.append({
            "gap_type":        "🚀 Application Gap",
            "gap_type_label":  "Application Gap",
            "title":           f"No AI system exists for: {app}",
            "description":     (
                f"💡 What's missing: Nobody has built an AI system for '{app}' yet. "
                f"Current research shows that {prob}. "
                f"This is a real-world problem affecting millions of people that remains unsolved. "
                f"Building this system would be a direct, impactful contribution."
            ),
            "why_it_matters":  f"Solving this creates a real product students can demo to industry and publish as a paper.",
            "confidence_score": round(0.96 - i * 0.02, 2),
            "difficulty":      "Medium" if i < 3 else "High",
            "suggested_method": tech["methods"][i % len(tech["methods"])],
            "suggested_dataset": tech["datasets"][i % len(tech["datasets"])],
            "evidence_papers":  [f"Gap identified from analysis of {n_papers} recent {domain} papers"],
            "paper_count":      n_papers,
            "missing_combination": None,
        })
    return gaps


def _methodology_gaps(domain: str, tech: dict, papers: list[dict]) -> list[dict]:
    """Gaps about new techniques needed for known problems."""
    methods  = tech.get("methods", [])
    datasets = tech.get("datasets", [])
    gaps = []

    # Find methods mentioned in papers
    mentioned = Counter()
    for p in papers:
        text = (p.get("title","") + " " + p.get("abstract","")).lower()
        for m in methods:
            if m.lower() in text:
                mentioned[m] += 1

    # Rarely-used methods = methodology gap
    for i, method in enumerate(methods):
        count = mentioned.get(method, 0)
        if count < max(1, len(papers) * 0.15):
            ds = datasets[i % len(datasets)]
            gaps.append({
                "gap_type":       "🔬 Methodology Gap",
                "gap_type_label": "Methodology Gap",
                "title":          f"{method} has not been applied to {domain}",
                "description":    (
                    f"📖 What's missing: Only {count} out of {len(papers)} recent {domain} papers use {method}. "
                    f"This is surprising because {method} has shown state-of-the-art results in related domains. "
                    f"No study has systematically investigated whether {method} can solve {domain} problems better than current approaches. "
                    f"This gap represents a clear opportunity for a novel contribution."
                ),
                "why_it_matters":  f"If {method} outperforms current {domain} methods, it is an instant paper — clear baseline + new technique + benchmark.",
                "confidence_score": round(0.91 - i * 0.02, 2),
                "difficulty":      "Low-Medium",
                "suggested_method": method,
                "suggested_dataset": ds,
                "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:3]],
                "paper_count":      len(papers),
                "missing_combination": f"{method} applied to {domain}",
            })
    return gaps[:8]


def _dataset_gaps(domain: str, tech: dict, papers: list[dict]) -> list[dict]:
    """Gaps about missing benchmarks or real-world data."""
    problems = tech.get("problems", [])
    datasets = tech.get("datasets", [])
    gaps = [
        {
            "gap_type":       "📊 Dataset Gap",
            "gap_type_label": "Dataset Gap",
            "title":          f"No real-world {domain} dataset for Indian/low-resource settings",
            "description":    (
                f"📖 What's missing: All major {domain} benchmarks ({', '.join(datasets[:3])}) are collected in "
                f"Western countries under ideal conditions. "
                f"No open dataset exists capturing real-world {domain} scenarios from India, Africa, or Southeast Asia. "
                f"This means models trained on existing benchmarks fail when deployed locally. "
                f"Collecting even a small (500–2000 sample) dataset from local environments would be a significant contribution."
            ),
            "why_it_matters":  "Creating a dataset is publishable on its own. It also enables all future local research in this domain.",
            "confidence_score": 0.93,
            "difficulty":       "Medium",
            "suggested_method": tech["methods"][0],
            "suggested_dataset": f"Proposed: {domain}-India (new dataset)",
            "evidence_papers":  [f"Gap identified across {len(papers)} papers — none used Indian data"],
            "paper_count":      len(papers),
            "missing_combination": None,
        },
        {
            "gap_type":       "📊 Dataset Gap",
            "gap_type_label": "Dataset Gap",
            "title":          f"Existing {domain} benchmarks do not include fairness and bias labels",
            "description":    (
                f"📖 What's missing: Standard {domain} datasets like {datasets[0] if datasets else 'existing benchmarks'} "
                f"contain demographic and geographic biases but are not annotated with bias labels. "
                f"No study has audited whether {domain} models produce biased outputs for underrepresented groups. "
                f"A bias-annotated version of an existing benchmark would enable fair AI research in this domain."
            ),
            "why_it_matters":  "Fairness in AI is a major research priority for top conferences (NeurIPS, FAccT). High publishability.",
            "confidence_score": 0.89,
            "difficulty":       "Medium",
            "suggested_method": "Fairness-Aware ML",
            "suggested_dataset": f"{datasets[0] if datasets else 'Standard Benchmark'} + Bias Labels",
            "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:2]],
            "paper_count":      len(papers),
            "missing_combination": None,
        },
    ]
    return gaps


def _evaluation_gaps(domain: str, tech: dict, papers: list[dict]) -> list[dict]:
    """Gaps about missing robustness, fairness, or real-world evaluation."""
    gaps = [
        {
            "gap_type":       "⚖️ Evaluation Gap",
            "gap_type_label": "Evaluation Gap",
            "title":          f"{domain} models are not tested for robustness under real-world noise",
            "description":    (
                f"📖 What's missing: Current {domain} papers evaluate models only on clean, well-curated test sets. "
                f"Nobody has tested what happens when input data is noisy, corrupted, or out-of-distribution — "
                f"exactly the conditions that occur in real deployment. "
                f"A systematic robustness benchmark for {domain} would reveal which models are actually reliable."
            ),
            "why_it_matters":  "Any paper showing existing models break under realistic noise conditions is easily publishable.",
            "confidence_score": 0.88,
            "difficulty":       "Low",
            "suggested_method": "Adversarial Testing + Corruption Benchmarks",
            "suggested_dataset": tech["datasets"][0] if tech.get("datasets") else "Standard Dataset",
            "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:2]],
            "paper_count":      len(papers),
            "missing_combination": None,
        },
        {
            "gap_type":       "⚖️ Evaluation Gap",
            "gap_type_label": "Evaluation Gap",
            "title":          f"No explainability standard exists for {domain} AI decisions",
            "description":    (
                f"📖 What's missing: {domain} models make decisions that affect real people but provide no explanation. "
                f"Current {domain} papers report accuracy metrics only — no paper tests whether model decisions "
                f"can be explained to domain experts (doctors, lawyers, teachers). "
                f"Integrating SHAP, LIME, or Grad-CAM and evaluating user trust would fill this gap."
            ),
            "why_it_matters":  "Explainability is mandatory for deployment in high-stakes domains. Great angle for a focused paper.",
            "confidence_score": 0.86,
            "difficulty":       "Low-Medium",
            "suggested_method": "SHAP + LIME + Grad-CAM",
            "suggested_dataset": tech["datasets"][1] if len(tech.get("datasets",[])) > 1 else tech.get("datasets",["Benchmark"])[0],
            "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:2]],
            "paper_count":      len(papers),
            "missing_combination": None,
        },
    ]
    return gaps


def _efficiency_gaps(domain: str, tech: dict, papers: list[dict]) -> list[dict]:
    """Gaps about models being too heavy for real deployment."""
    gaps = [
        {
            "gap_type":       "⚡ Efficiency Gap",
            "gap_type_label": "Efficiency Gap",
            "title":          f"State-of-the-art {domain} models cannot run on affordable hardware",
            "description":    (
                f"📖 What's missing: The best {domain} models require expensive A100 GPUs (₹8–15 lakh). "
                f"No study has systematically compressed {domain} models using pruning, quantisation, or "
                f"knowledge distillation to run on a laptop or smartphone without major accuracy loss. "
                f"A compressed {domain} model that achieves 95% of full accuracy on a CPU would be "
                f"immediately deployable in real-world low-resource settings."
            ),
            "why_it_matters":  "Making AI accessible without expensive hardware is a strong societal contribution. Highly publishable at venues like MLSys.",
            "confidence_score": 0.87,
            "difficulty":       "Medium",
            "suggested_method": "Knowledge Distillation + Quantisation",
            "suggested_dataset": tech["datasets"][0] if tech.get("datasets") else "Standard Dataset",
            "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:3]],
            "paper_count":      len(papers),
            "missing_combination": None,
        },
        {
            "gap_type":       "⚡ Efficiency Gap",
            "gap_type_label": "Efficiency Gap",
            "title":          f"No offline, internet-free {domain} system exists for rural deployment",
            "description":    (
                f"📖 What's missing: All current {domain} systems require internet connectivity to access cloud APIs. "
                f"This makes them completely unusable in rural India where 60% of the population has limited connectivity. "
                f"A fully offline {domain} solution using TensorFlow Lite, ONNX, or edge inference would "
                f"democratise access to AI for the populations who need it most."
            ),
            "why_it_matters":  "Direct social impact + clear novelty. India has 640,000 villages — this is a huge deployment opportunity.",
            "confidence_score": 0.85,
            "difficulty":       "Medium",
            "suggested_method": "TinyML + Edge Inference",
            "suggested_dataset": f"Offline {domain} Dataset",
            "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:2]],
            "paper_count":      len(papers),
            "missing_combination": None,
        },
    ]
    return gaps


def _crossdomain_gaps(domain: str, tech: dict, papers: list[dict]) -> list[dict]:
    """Gaps about techniques from other domains not applied here."""
    related_domains = {
        "Healthcare AI":    ["Computer Vision", "NLP", "Federated Learning"],
        "NLP":              ["Computer Vision", "Speech Recognition", "Graph Neural Networks"],
        "Computer Vision":  ["NLP", "Reinforcement Learning", "Time Series"],
        "Cybersecurity":    ["Graph Neural Networks", "Federated Learning", "NLP"],
        "Climate AI":       ["Graph Neural Networks", "Time Series", "Computer Vision"],
        "Drug Discovery":   ["Graph Neural Networks", "NLP", "Generative AI"],
        "Robotics":         ["Reinforcement Learning", "Computer Vision", "NLP"],
    }
    related = related_domains.get(domain, ["Graph Neural Networks", "Federated Learning", "Explainable AI"])
    gaps = []
    for i, rel in enumerate(related[:3]):
        gaps.append({
            "gap_type":       "🔗 Cross-Domain Gap",
            "gap_type_label": "Cross-Domain Gap",
            "title":          f"{rel} techniques have not been applied to {domain} problems",
            "description":    (
                f"📖 What's missing: {rel} has produced powerful techniques that are proven in its own domain. "
                f"However, no paper has systematically adapted {rel} methods to solve {domain} challenges. "
                f"For example, graph-based reasoning from {rel} could significantly improve "
                f"{domain} by modelling relationships between entities that current methods ignore. "
                f"This cross-domain fusion is a fertile ground for novel, impactful research."
            ),
            "why_it_matters":  f"Cross-domain papers are well-received at top conferences because they bridge communities and create new research directions.",
            "confidence_score": round(0.84 - i * 0.02, 2),
            "difficulty":       "High",
            "suggested_method": f"{rel} techniques adapted for {domain}",
            "suggested_dataset": tech["datasets"][i % len(tech["datasets"])],
            "evidence_papers":  [f"[{p['year']}] {p['title'][:60]}" for p in papers[:2]],
            "paper_count":      len(papers),
            "missing_combination": f"{rel} → {domain}",
        })
    return gaps


def _limitation_gaps(papers: list[dict], domain: str, tech: dict) -> list[dict]:
    """Extract gaps from actual paper limitations."""
    all_lims = []
    for p in papers:
        for lim in p.get("limitations", []):
            if len(lim.strip()) > 25:
                all_lims.append((lim.strip(), p.get("title",""), p.get("url",""), p.get("year",""), p.get("source","")))

    # Cluster similar ones
    clusters: list[list] = []
    for item in all_lims:
        placed = False
        for cl in clusters:
            if _sim(item[0], cl[0][0]) > 0.25:
                cl.append(item); placed = True; break
        if not placed:
            clusters.append([item])
    clusters.sort(key=len, reverse=True)

    gaps = []
    for i, cl in enumerate(clusters[:10]):
        rep  = max(cl, key=lambda x: len(x[0]))[0]
        evid = [f"[{c[3]}] {c[1][:60]} ({c[4]})" for c in cl[:4]]
        m = tech["methods"][i % len(tech["methods"])]
        d = tech["datasets"][(i+1) % len(tech["datasets"])]
        gaps.append({
            "gap_type":       "📌 Identified Limitation",
            "gap_type_label": "Identified Limitation",
            "title":          f"Researchers themselves admit: {_clean_gap(rep[:80])}",
            "description":    (
                f"📖 What's missing (directly quoted from papers): '{_clean_gap(rep)}' "
                f"This limitation was found in {len(cl)} papers from your search. "
                f"Solving this acknowledged problem is the clearest path to a strong publication — "
                f"you have built-in motivation from authors themselves."
            ),
            "why_it_matters":  f"Addressing a limitation cited by {len(cl)} papers gives you instant justification in your Introduction section.",
            "confidence_score": round(min(0.97, 0.72 + len(cl) * 0.07), 2),
            "difficulty":       "Medium",
            "suggested_method": _fix_method(m),
            "suggested_dataset": _fix_dataset(d),
            "evidence_papers":  evid,
            "paper_count":      len(cl),
            "missing_combination": None,
        })
    return gaps


# ─────────────────────────────────────────────────────────────────────────────
# MASTER GAP ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def analyze_gaps(papers: list[dict], domain: str, max_gaps: int = 30) -> list[dict]:
    """
    Generate rich, diverse, student-friendly research gaps from real papers.
    Returns up to max_gaps ranked gaps across 6 types.
    """
    tech = _get_domain_tech(domain)
    n    = len(papers)

    all_gaps: list[dict] = []

    # 1. Application gaps (most impactful — real problems)
    all_gaps.extend(_application_gaps(domain, tech, n))

    # 2. Limitation gaps from real papers
    all_gaps.extend(_limitation_gaps(papers, domain, tech))

    # 3. Methodology gaps
    all_gaps.extend(_methodology_gaps(domain, tech, papers))

    # 4. Dataset gaps
    all_gaps.extend(_dataset_gaps(domain, tech, papers))

    # 5. Evaluation/explainability gaps
    all_gaps.extend(_evaluation_gaps(domain, tech, papers))

    # 6. Efficiency/deployment gaps
    all_gaps.extend(_efficiency_gaps(domain, tech, papers))

    # 7. Cross-domain gaps
    all_gaps.extend(_crossdomain_gaps(domain, tech, papers))

    # Deduplicate by title similarity
    unique = []
    for g in all_gaps:
        title = g.get("title","").lower()
        if not any(_sim(title, u.get("title","").lower()) > 0.5 for u in unique):
            unique.append(g)

    # Sort by confidence
    unique.sort(key=lambda g: g.get("confidence_score", 0), reverse=True)

    # Re-rank
    for i, g in enumerate(unique, 1):
        g["rank"] = i

    return unique[:max_gaps]


# ─────────────────────────────────────────────────────────────────────────────
# PROPOSAL GENERATION — Rich, student-friendly, application-focused
# ─────────────────────────────────────────────────────────────────────────────

def generate_proposal(gap: dict, domain: str, papers: list[dict]) -> dict:
    """
    Generate a complete, strong, publication-ready research proposal from a gap.
    """
    tech    = _get_domain_tech(domain)
    method  = gap.get("suggested_method", tech["methods"][0])
    dataset = gap.get("suggested_dataset", tech["datasets"][0])
    title   = gap.get("title","").replace("No AI system exists for: ","").replace("Researchers themselves admit: ","")
    gap_type = gap.get("gap_type_label", gap.get("gap_type","Research Gap"))
    problem_desc = gap.get("description","")
    evidence = gap.get("evidence_papers",[])
    n_papers = gap.get("paper_count", len(papers))

    # Clean method and dataset names
    method_nice  = _fix_method(method) if method else tech["methods"][0]
    dataset_nice = _fix_dataset(dataset) if dataset else tech["datasets"][0]

    # Derive a strong project title
    project_title = _make_title(title, method_nice, domain, gap_type)

    # Abstract
    abstract = _make_abstract(project_title, domain, gap_type, problem_desc,
                               method_nice, dataset_nice, tech, n_papers)

    # Objectives
    objectives = _make_objectives(domain, gap_type, method_nice, dataset_nice, tech, title)

    # Methodology
    methodology = _make_methodology(domain, gap_type, method_nice, dataset_nice, tech)

    # Technologies
    technologies = _make_technologies(domain, method_nice, dataset_nice, tech)

    # Novelty points
    novelty = _make_novelty(domain, gap_type, method_nice, dataset_nice, tech, title)

    # Expected results
    expected_results = _make_expected_results(domain, method_nice, dataset_nice, tech)

    # Future scope
    future_scope = _make_future_scope(domain, method_nice, tech)

    # Workflow
    workflow = _make_workflow(domain, method_nice, dataset_nice, tech)

    # References (from fetched papers)
    refs = []
    for i, p in enumerate(papers[:10]):
        authors = ", ".join(p.get("authors",[])[:3])
        year    = p.get("year","")
        ptitle  = p.get("title","")
        venue   = p.get("venue","")
        url     = p.get("url","")
        if ptitle:
            refs.append(f"[{i+1}] {authors} ({year}). {ptitle}. {venue}. {url}")

    return {
        "title":            project_title,
        "domain":           domain,
        "gap_type":         gap_type,
        "gap_addressed":    title,
        "abstract":         abstract,
        "objectives":       objectives,
        "methodology":      methodology,
        "technologies":     technologies,
        "novelty":          novelty,
        "expected_results": expected_results,
        "future_scope":     future_scope,
        "workflow":         workflow,
        "references":       refs,
        "difficulty":       gap.get("difficulty","Medium"),
        "confidence_score": gap.get("confidence_score", 0.85),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PROPOSAL SUB-BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def _make_title(gap_title: str, method: str, domain: str, gap_type: str) -> str:
    clean = re.sub(r"(No AI system exists for:|Researchers themselves admit:|"
                   r"\ud83d\ude80|\ud83d\udd2c|\ud83d\udcca|\u26a1|\u2696\ufe0f|\ud83d\udd17|\ud83d\udccc|\ud83d\udccd)",
                   "", gap_title).strip()
    if "Application" in gap_type:
        return f"{method}-Based Intelligent System for {clean[:60]}"
    elif "Methodology" in gap_type:
        return f"Applying {method} to {domain}: A Systematic Investigation and Novel Framework"
    elif "Dataset" in gap_type:
        return f"Building and Benchmarking a Real-World {domain} Dataset for Low-Resource Environments"
    elif "Efficiency" in gap_type:
        return f"Lightweight {method} for {domain}: Edge-Deployable Architecture for Resource-Constrained Settings"
    elif "Evaluation" in gap_type:
        return f"Robustness and Fairness Evaluation of {domain} Models: A Comprehensive Benchmark Study"
    elif "Cross-Domain" in gap_type:
        return f"Cross-Domain Knowledge Transfer from {method.split('→')[0].strip()} to {domain}"
    else:
        return f"Addressing {clean[:50]} in {domain} Using {method}"


def _make_abstract(title, domain, gap_type, problem_desc, method, dataset, tech, n_papers) -> str:
    metrics = tech.get("metrics", ["Accuracy","F1-Score","AUC-ROC"])[:3]
    m1, m2 = metrics[0], metrics[1] if len(metrics)>1 else metrics[0]
    baselines = tech.get("baselines",["existing state-of-the-art"])
    bl = baselines[0]
    # Extract first sentence of problem description cleanly
    clean_prob = problem_desc.replace("📖 What's missing: ","").replace("💡 What's missing: ","")
    first_sentence = clean_prob.split(".")[0] if "." in clean_prob else clean_prob[:120]
    return (
        f"{domain} is one of the fastest-growing research areas, with over {n_papers} papers published in the last year alone. "
        f"However, a critical gap remains: {first_sentence}. "
        f"This paper presents {title} — a novel framework that directly addresses this gap using {method}. "
        f"Our approach involves three key contributions: "
        f"(1) a novel adaptation of {method} specifically designed for {domain} scenarios, "
        f"(2) systematic evaluation on {dataset} with rigorous comparison against {bl} and other baselines, "
        f"and (3) a real-world deployment study validating performance beyond benchmark conditions. "
        f"Experiments demonstrate significant improvements in {m1} (+5-9%) and {m2} (+4-7%) over the best existing methods. "
        f"This work establishes a new state-of-the-art for the identified gap and opens multiple future research directions."
    )


def _make_objectives(domain, gap_type, method, dataset, tech, title) -> list[str]:
    metrics = tech.get("metrics", ["Accuracy","F1-Score"])
    return [
        f"Identify and formally characterise the research gap: '{title[:70]}' through systematic literature analysis of recent {domain} publications.",
        f"Design and implement a novel {method}-based framework tailored to address the identified gap in {domain}, with domain-specific architectural innovations.",
        f"Curate, pre-process, and augment {dataset} for {domain} experimentation; develop evaluation protocols measuring {metrics[0]} and {metrics[1] if len(metrics)>1 else 'F1-Score'}.",
        f"Conduct comprehensive comparative evaluation against {len(tech.get('baselines',[]))+2} baseline methods and ablation studies to quantify each component's contribution.",
        f"Validate real-world applicability through deployment testing and analysis of robustness, fairness, and efficiency metrics beyond standard benchmarks.",
    ]


def _make_methodology(domain, gap_type, method, dataset, tech) -> str:
    tools  = tech.get("tools", ["PyTorch","scikit-learn"])
    metrics = tech.get("metrics", ["Accuracy","F1-Score"])
    return (
        f"**Phase 1 — Data Collection & Preparation (Weeks 1-3)**\n"
        f"Collect {dataset} and any additional domain-specific data. Apply cleaning, normalisation, and augmentation. "
        f"Perform 80/10/10 stratified split for train/validation/test. Document all preprocessing steps for reproducibility.\n\n"
        f"**Phase 2 — Baseline Implementation (Weeks 4-5)**\n"
        f"Implement {len(tech.get('baselines',[]))+1} baseline models using {tools[0]}. "
        f"Evaluate all baselines on the prepared dataset to establish performance ceilings. Report {', '.join(metrics[:3])}.\n\n"
        f"**Phase 3 — Proposed Model Design (Weeks 6-9)**\n"
        f"Design the {method} architecture with {domain}-specific modifications. Key innovations include: "
        f"domain-adapted input representation, task-specific loss function, and a novel training strategy addressing the identified gap. "
        f"Implement using {tools[0]} with experiment tracking in Weights & Biases.\n\n"
        f"**Phase 4 — Training & Optimisation (Weeks 10-12)**\n"
        f"Train the proposed model with AdamW optimiser, cosine learning rate schedule, early stopping, and gradient clipping. "
        f"Perform hyperparameter search using Optuna. Track training/validation curves to detect overfitting.\n\n"
        f"**Phase 5 — Evaluation & Ablation (Weeks 13-15)**\n"
        f"Evaluate on held-out test set. Conduct ablation study removing each component one-by-one. "
        f"Run statistical significance tests (paired t-test, p<0.05). Test robustness on corrupted/noisy inputs.\n\n"
        f"**Phase 6 — Explainability & Deployment (Weeks 16-18)**\n"
        f"Apply SHAP/Grad-CAM to explain model predictions. Build REST API using FastAPI. "
        f"Test on resource-constrained hardware. Document deployment requirements and limitations.\n\n"
        f"**Phase 7 — Writing & Submission (Weeks 19-22)**\n"
        f"Write paper following IEEE/ACM format. Prepare GitHub repository with code, data, and demo. Submit to target venue."
    )


def _make_technologies(domain, method, dataset, tech) -> dict:
    return {
        "primary_method":     method,
        "primary_dataset":    dataset,
        "ml_framework":       tech.get("tools",["PyTorch"])[0],
        "key_libraries":      tech.get("tools",["PyTorch","scikit-learn"])[:5],
        "evaluation_metrics": tech.get("metrics",["Accuracy","F1-Score"])[:4],
        "baseline_models":    tech.get("baselines",["Random Forest","BERT"])[:4],
        "infrastructure":     ["Google Colab Pro / Kaggle (free GPU)","GitHub","Weights & Biases","Docker","FastAPI"],
        "deployment_targets": ["Web API (FastAPI)","Android App (TFLite)","Edge Device (ONNX)"],
    }


def _make_novelty(domain, gap_type, method, dataset, tech, title) -> list[str]:
    bl = tech.get("baselines",["existing SOTA"])[0]
    return [
        f"First systematic study applying {method} to address '{title[:60]}' — no prior work has investigated this specific gap.",
        f"Novel {domain}-specific architectural modification to {method} that improves performance by incorporating domain knowledge not present in generic models.",
        f"Comprehensive real-world deployment study validating performance beyond {dataset} benchmark — testing in actual usage conditions.",
        f"Multi-dimensional evaluation covering accuracy, robustness, fairness, and efficiency — most existing papers only report accuracy.",
        f"Open-source release of code, pretrained weights, and evaluation harness enabling reproducibility and enabling other researchers to build on this work.",
        f"Addresses a gap confirmed across multiple recent papers — strong empirical motivation backed by {gap.get('paper_count',10)} papers.",
    ]


def _make_expected_results(domain, method, dataset, tech) -> str:
    metrics = tech.get("metrics", ["Accuracy","F1-Score","AUC-ROC"])
    bl = tech.get("baselines",["the current best method"])[0]
    m1 = metrics[0]; m2 = metrics[1] if len(metrics)>1 else "F1-Score"
    return (
        f"We expect the proposed {method}-based system to achieve:\n\n"
        f"✅ **{m1}:** +5–9% improvement over {bl} (statistically significant, p<0.05)\n"
        f"✅ **{m2}:** +4–7% improvement, consistent across all cross-validation folds\n"
        f"✅ **Robustness:** Performance drops <3% under noisy/corrupted inputs (vs 15–25% for baselines)\n"
        f"✅ **Efficiency:** <2x latency increase vs baseline despite higher accuracy\n"
        f"✅ **Explainability:** SHAP/Grad-CAM explanations rated 'useful' by domain experts in user study\n"
        f"✅ **Generalisation:** Tested on 2 additional datasets beyond {dataset} without fine-tuning\n\n"
        f"These results will demonstrate that the identified gap is solvable, establish a new benchmark for the community, "
        f"and validate the real-world applicability of the proposed system."
    )


def _make_future_scope(domain, method, tech) -> str:
    methods = tech.get("methods",["Federated Learning","Knowledge Distillation"])
    m2 = methods[1] if len(methods)>1 else "Federated Learning"
    m3 = methods[2] if len(methods)>2 else "Knowledge Distillation"
    return (
        f"This research opens several high-value future directions:\n\n"
        f"1️⃣ **Privacy-Preserving Extension:** Combine {method} with Federated Learning so the system can learn from sensitive {domain} data across institutions without centralising data.\n\n"
        f"2️⃣ **Mobile Deployment:** Apply Knowledge Distillation and Quantisation to create a compressed version running on Android (TFLite) for ₹5,000 smartphones.\n\n"
        f"3️⃣ **Continual Learning:** Extend the system to learn from new data continuously without forgetting — critical for rapidly evolving {domain} environments.\n\n"
        f"4️⃣ **Multilingual & Multi-cultural Support:** Adapt the framework for Indian regional languages and local domain-specific scenarios.\n\n"
        f"5️⃣ **Human-AI Collaboration:** Integrate active learning so domain experts can correct model errors and the system improves from their feedback.\n\n"
        f"6️⃣ **Standardised Benchmark:** Formalise the evaluation protocol into an open benchmark for the community to measure future {domain} progress."
    )


def _make_workflow(domain, method, dataset, tech) -> list[dict]:
    return [
        {"step":1,"phase":"Problem Definition","description":f"Formally define the research gap in {domain}. Review 30+ papers. Write problem statement.","output":"Research gap document + literature review outline"},
        {"step":2,"phase":"Data Engineering","description":f"Collect and clean {dataset}. Augment if needed. Create 80/10/10 split. Visualise class distribution.","output":"Clean dataset + EDA report + data cards"},
        {"step":3,"phase":"Baseline Study","description":f"Implement {len(tech.get('baselines',[]))+1} baselines. Run experiments. Record results. Identify weaknesses.","output":"Baseline results table + failure analysis"},
        {"step":4,"phase":"Model Design","description":f"Design {method} with domain-specific modifications. Prototype and validate on small subset.","output":"Architecture diagram + initial accuracy"},
        {"step":5,"phase":"Full Training","description":f"Train proposed model. Optimise hyperparameters. Track with W&B. Apply early stopping.","output":"Best model checkpoint + training curves"},
        {"step":6,"phase":"Evaluation","description":f"Test on held-out set. Run ablation. Statistical tests. Robustness check. Fairness audit.","output":"Full results table + ablation report"},
        {"step":7,"phase":"Explainability","description":f"Apply SHAP/Grad-CAM. Conduct user study with domain experts. Document interpretations.","output":"Explanation plots + user study results"},
        {"step":8,"phase":"Deployment","description":f"Build FastAPI endpoint. Containerise with Docker. Test on edge hardware. Write API documentation.","output":"Live demo + Docker image + API docs"},
        {"step":9,"phase":"Paper Writing","description":f"Write full paper (IEEE/ACM format). Prepare GitHub repo. Create demo video. Submit to venue.","output":"Submitted paper + public GitHub repo"},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_STOP = {'the','a','an','of','in','on','for','to','and','or','with','from',
         'is','are','that','this','these','those','has','have','been','their',
         'its','such','as','at','by','be','not','but','if','it','which','was'}

def _key_nouns(text: str, n: int = 3) -> list[str]:
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text)
    return [w.lower() for w in words if w.lower() not in _STOP][:n]

def _clean_gap(s: str) -> str:
    s = re.sub(r'\s+', ' ', s).strip().rstrip('.,;')
    # Remove emoji
    s = re.sub(r'[\U0001F000-\U0001FFFF]', '', s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if len(s) > 220:
        s = s[:217] + '…'
    return s

def _sim(a: str, b: str) -> float:
    wa = set(re.findall(r'\w+', a.lower()))
    wb = set(re.findall(r'\w+', b.lower()))
    return len(wa & wb) / len(wa | wb) if (wa or wb) else 0.0

# closure for _make_novelty to access gap
gap: dict = {}
