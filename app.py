import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import pandas as pd
import numpy as np
import random
from collections import defaultdict
import os

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Meta-Emotion AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for "Cool AF" look
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(to right, #1e1e2e, #2d2d44);
        color: #cdd6f4;
    }
    .stTextInput > div > div > input {
        background-color: #313244;
        color: #cdd6f4;
        border-radius: 10px;
        border: 1px solid #45475a;
    }
    .stButton > button {
        background: linear-gradient(45deg, #89b4fa, #74c7ec);
        color: #1e1e2e;
        border: none;
        border-radius: 20px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 15px rgba(137, 180, 250, 0.5);
    }
    .prediction-card {
        background-color: #313244;
        padding: 20px;
        border-radius: 15px;
        border-left: 5px solid #a6e3a1;
        margin-top: 20px;
    }
    .support-card {
        background-color: #45475a;
        padding: 10px;
        border-radius: 8px;
        margin-bottom: 8px;
        font-size: 0.9em;
    }
</style>
""", unsafe_allow_html=True)

# --- SETUP ---
# Try to use GPU, but fallback to CPU if OOM or unavailable
try:
    if torch.cuda.is_available():
        # Test allocation
        t = torch.tensor([1.0]).cuda()
        DEVICE = torch.device('cuda')
    else:
        DEVICE = torch.device('cpu')
except RuntimeError: # Catch OOM or other CUDA errors during init
    DEVICE = torch.device('cpu')

print(f"🚀 Running on device: {DEVICE}")

MAX_LEN = 64
N_WAY = 5

@st.cache_resource
def load_tokenizer():
    return AutoTokenizer.from_pretrained('bert-base-uncased')

tokenizer = load_tokenizer()

# --- MODEL DEFINITION (Must match notebook) ---
def euclidean_distance(x, y):
    n, m, d = x.size(0), y.size(0), x.size(1)
    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)
    return torch.pow(x - y, 2).sum(2)

class AttentiveProtoNetBERT(nn.Module):
    def __init__(self):
        super(AttentiveProtoNetBERT, self).__init__()
        self.bert = AutoModel.from_pretrained('bert-base-uncased')
        self.attention = nn.Linear(768, 1)

    def get_embeddings(self, inputs):
        return self.bert(**inputs).last_hidden_state[:, 0, :]

    def forward(self, s_tok, s_lbl, q_tok, n_way):
        s_emb = self.get_embeddings(s_tok)
        q_emb = self.get_embeddings(q_tok)

        prototypes = []
        for i in range(n_way):
            mask = (s_lbl == i)
            class_embs = s_emb[mask]
            if len(class_embs) == 0:
                prototypes.append(torch.zeros(768).to(s_emb.device))
                continue

            weights = F.softmax(self.attention(class_embs), dim=0)
            prototypes.append(torch.sum(weights * class_embs, dim=0))

        dists = euclidean_distance(q_emb, torch.stack(prototypes))
        return -dists

# --- DATASET DEFINITION ---
class GoEmotionsDataset:
    def __init__(self, df):
        self.df = df
        self.data_by_class = defaultdict(list)
        for _, row in df.iterrows():
            self.data_by_class[row['emotion_name']].append(row['text'])
        self.classes = list(self.data_by_class.keys())

    def get_episode(self, n_way, k_shot, q_query, specific_classes=None):
        target_classes = specific_classes if specific_classes else random.sample(self.classes, n_way)
        s_txt, s_lbl, q_txt, q_lbl = [], [], [], []
        local_map = {name: i for i, name in enumerate(target_classes)}

        for name in target_classes:
            samples = random.sample(self.data_by_class[name], k_shot + q_query)
            s_txt.extend(samples[:k_shot])
            s_lbl.extend([local_map[name]] * k_shot)
            q_txt.extend(samples[k_shot:])
            q_lbl.extend([local_map[name]] * q_query)

        return s_txt, torch.tensor(s_lbl), q_txt, torch.tensor(q_lbl)

    def tokenize(self, texts, device):
        return tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)

# --- LOAD DATA & MODEL ---
@st.cache_resource
def get_data_and_model():
    global DEVICE
    with st.spinner("📥 Loading GoEmotions Dataset & BERT Model..."):
        # 1. Load Data
        dataset = load_dataset("go_emotions", split="train")
        df = dataset.to_pandas()
        df = df[df['labels'].apply(len) == 1].copy()
        df['label'] = df['labels'].apply(lambda x: x[0])
        
        labels_list = dataset.features['labels'].feature.names
        id2label = {i: name for i, name in enumerate(labels_list)}
        df['emotion_name'] = df['label'].map(id2label)
        
        counts = df['emotion_name'].value_counts()
        valid_emotions = counts[counts > 200].index.tolist()
        
        test_emotions = ['optimism', 'nervousness', 'disapproval', 'joy', 'confusion']
        test_df = df[df['emotion_name'].isin(test_emotions)].reset_index(drop=True)
        
        test_ds = GoEmotionsDataset(test_df)
        
        # 2. Load Model
        try:
            model = AttentiveProtoNetBERT().to(DEVICE)
            if os.path.exists("proto_model.pth"):
                model.load_state_dict(torch.load("proto_model.pth", map_location=DEVICE))
                model.eval()
            else:
                st.error("❌ Model file 'proto_model.pth' not found! Please run the save cell in the notebook first.")
                st.stop()
        except RuntimeError as e:
            if "out of memory" in str(e):
                st.warning("⚠️ GPU Out of Memory! Falling back to CPU. (Tip: Close other notebooks to free up GPU)")
                DEVICE = torch.device('cpu')
                model = AttentiveProtoNetBERT().to(DEVICE)
                model.load_state_dict(torch.load("proto_model.pth", map_location=DEVICE))
                model.eval()
            else:
                raise e
            
    return test_ds, model

test_ds, model = get_data_and_model()
# Ensure we use the device the model is actually on (handles CPU fallback from cache)
MODEL_DEVICE = next(model.parameters()).device

# --- SETTINGS ---
k_shot = 5

# --- MAIN UI ---
st.title("🧠 Meta-Learning Emotion Classifier")
st.markdown("Type a sentence below, and the AI will classify its emotion by comparing it to a few examples.")

user_input = st.text_input("How are you feeling?", "The department made a shit road i don't like")

if st.button("Analyze Emotion 🚀"):
    if not user_input:
        st.warning("Please enter some text.")
    else:
        # Run Inference
        with st.spinner("🤔 Thinking..."):
            # Create Episode
            s_txt, s_lbl, _, _ = test_ds.get_episode(N_WAY, k_shot, 0, specific_classes=test_ds.classes)
            
            with torch.no_grad():
                s_tok = test_ds.tokenize(s_txt, MODEL_DEVICE)
                q_tok = tokenizer(user_input, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN).to(MODEL_DEVICE)
                
                # Get Embeddings & Attention
                s_emb = model.get_embeddings(s_tok)
                q_emb = model.get_embeddings(q_tok)
                
                prototypes = []
                stored_weights = {}
                
                for i in range(N_WAY):
                    mask = (s_lbl.to(MODEL_DEVICE) == i)
                    class_embs = s_emb[mask]
                    
                    scores = model.attention(class_embs)
                    weights = F.softmax(scores, dim=0).squeeze().cpu().numpy()
                    stored_weights[i] = weights
                    prototypes.append(torch.sum(F.softmax(scores, dim=0) * class_embs, dim=0))
                
                # Distance & Prediction
                dists = euclidean_distance(q_emb, torch.stack(prototypes))
                pred_idx = torch.argmin(dists).item()
                pred_emotion = test_ds.classes[pred_idx]

        # Display Result
        st.markdown(f"""
        <div class="prediction-card">
            <h2>🎯 Prediction: <span style="color: #a6e3a1">{pred_emotion.upper()}</span></h2>
            <p>Confidence Score (Distance): {dists[0][pred_idx]:.4f}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Display Support Set Analysis
        st.markdown("### 🧐 Why this decision?")
        st.markdown(f"The model compared your text to **{k_shot} examples** of *{pred_emotion}*. Here are the most influential ones:")
        
        # Get top examples for the predicted class
        cls_indices = (s_lbl == pred_idx).nonzero(as_tuple=True)[0].cpu().numpy()
        weights = stored_weights[pred_idx]
        sorted_indices = np.argsort(weights)[::-1] # High weight first
        
        cols = st.columns(3)
        for i in range(min(3, len(sorted_indices))):
            idx = sorted_indices[i]
            example_text = s_txt[cls_indices[idx]]
            weight = weights[idx]
            
            with cols[i]:
                st.markdown(f"""
                <div class="support-card">
                    <div style="font-size: 0.8em; color: #89b4fa;">Influence: {weight:.1%}</div>
                    <div>"{example_text}"</div>
                </div>
                """, unsafe_allow_html=True)

        # Show other candidates
        with st.expander("See distances to other emotions"):
            dist_dict = {test_ds.classes[i]: dists[0][i].item() for i in range(N_WAY)}
            sorted_dists = dict(sorted(dist_dict.items(), key=lambda item: item[1]))
            st.write(sorted_dists)

# --- GRAPHS SECTION ---
st.markdown("---")
st.header("📊 Benchmark Performance")

if os.path.exists("benchmark_results.csv"):
    import seaborn as sns
    import matplotlib.pyplot as plt

    df_res = pd.read_csv("benchmark_results.csv")
    
    # Set style
    sns.set_theme(style="whitegrid")
    plt.style.use("default")
    
    # Create Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📈 Overall Distribution", "🚀 Meta-Advantage", "📉 Stability"])
    
    with tab1:
        st.subheader("Overall Performance Distribution")
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        sns.boxplot(x='Scenario', y='Accuracy', hue='Model', data=df_res, palette=['#4c72b0', '#dd8452'], ax=ax1)
        sns.stripplot(x='Scenario', y='Accuracy', hue='Model', data=df_res, dodge=True, color='black', alpha=0.4, ax=ax1, legend=False)
        ax1.set_ylim(0, 1.05)
        st.pyplot(fig1)
        
    with tab2:
        st.subheader("Meta-Learner 'Advantage' over BERT")
        # Calculate Summary
        summary = df_res.groupby(['Scenario', 'Model'])['Accuracy'].mean()
        
        # Prepare Gap Data safely
        gap_data = {'Scenario': [], 'Improvement': []}
        for shot in ['1-Shot', '5-Shot']:
            try:
                meta_acc = summary.loc[(shot, 'Meta-Learner')]
                bert_acc = summary.loc[(shot, 'BERT Baseline')]
                gap_data['Scenario'].append(shot)
                gap_data['Improvement'].append(meta_acc - bert_acc)
            except KeyError:
                pass
                
        if gap_data['Scenario']:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.barplot(x='Scenario', y='Improvement', data=pd.DataFrame(gap_data), palette="Greens", ax=ax2, edgecolor='black')
            ax2.set_ylabel("Accuracy Gain (Percentage Points)")
            for index, value in enumerate(gap_data['Improvement']):
                ax2.text(index, value + 0.01, f"+{value*100:.1f}%", ha='center', color='black', fontsize=12, fontweight='bold')
            st.pyplot(fig2)
        else:
            st.warning("Insufficient data to calculate advantage gap.")

    with tab3:
        st.subheader("Stability Analysis (Consistency across Episodes)")
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        sns.lineplot(x='Run', y='Accuracy', hue='Model', style='Scenario', markers=True, dashes=False, data=df_res, ax=ax3, linewidth=2)
        ax3.set_ylabel("Accuracy")
        ax3.set_xlabel("Episode ID")
        st.pyplot(fig3)

else:
    st.info("ℹ️ **Want to see the graphs?**\n\nRun the benchmark cell in the notebook (`meta_learning.ipynb`) to generate `benchmark_results.csv`, then click the button below.")
    if st.button("🔄 Load Graphs"):
        st.rerun()
