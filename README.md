# Seam Carving – Content-Aware Image Resizer (Streamlit)

**Live demo:** https://seam-carving-image-resizer.streamlit.app/

A small web app that reduces image width by removing low-energy vertical seams.
It uses Sobel energy + dynamic programming + seam backtracking.

## Run locally

### 1. Create and activate a virtual environment (recommended)

```bash
python -m venv venv
```

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Run the application

```bash
streamlit run app.py
```

Open your browser at:
```
http://localhost:8501
```

---

### 4. Stop the application

Press:
```
Ctrl + C
```

Deactivate the virtual environment:
```bash
deactivate
```

