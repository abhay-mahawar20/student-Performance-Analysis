# 🐙 GitHub par Project Upload Karna

## 1. Pehli baar setup

1. https://git-scm.com se **Git** install karo.
2. https://github.com par free account banao.
3. Terminal mein apni pehchaan set karo (ek baar):
   ```
   git config --global user.name "Tumhara Naam"
   git config --global user.email "tumhara-email@example.com"
   ```
4. Check: `git --version`

## 2. GitHub par repository banao

1. GitHub → **New repository**
2. Name: `student-performance-analysis`
3. Description: `Student Performance Analysis System using Python, ML and Streamlit (synthetic data)`
4. **Public** chuno. **README / .gitignore / license mat add karo** (hamare paas pehle se hain).
5. **Create repository**

## 3. Local project upload karo

VS Code terminal mein (project root mein):

```
git init
git add .
git commit -m "Initial commit: Student Performance Analysis System"
git branch -M main
git remote add origin https://github.com/TUMHARA-USERNAME/student-performance-analysis.git
git push -u origin main
```

Pehli baar push par browser mein login maanga ja sakta hai.

## 4. Baad mein changes upload karna

```
git add .
git commit -m "Short message: kya badla"
git push
```

## 5. Upload se pehle checklist

- [ ] `venv/` folder upload nahi ho raha (`.gitignore` mein hai)
- [ ] Koi password / personal data nahi hai
- [ ] README mein dataset ko **synthetic** likha hai
- [ ] `screenshots/` mein dashboard ke screenshots daale
- [ ] README mein apna naam, college, guide ka naam add kiya
- [ ] `python main.py` aur `python -m unittest discover tests` dono chalte hain

## 6. Repository ko professional banao

- GitHub repo ke **About** section mein topics add karo: `python`, `data-analysis`, `machine-learning`, `streamlit`, `pandas`, `scikit-learn`
- README ke upar screenshots lagao
- Optional: Streamlit Community Cloud par free deploy (share.streamlit.io): repo connect karo, main file `app.py`. Deploy par pehle `python main.py` ke generated files (dataset aur model) repo mein hone chahiye, ya app startup par pipeline chalao.

## Common Git Errors

| Error | Solution |
|---|---|
| `git is not recognized` | Git install karo aur VS Code restart |
| `remote origin already exists` | `git remote set-url origin <URL>` |
| `failed to push` / `rejected` | `git pull origin main --allow-unrelated-histories` phir `git push` |
| Authentication fail | GitHub Personal Access Token use karo (Settings → Developer settings → Tokens) |
