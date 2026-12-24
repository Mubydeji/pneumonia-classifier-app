# Pneumonia X-ray web app

Upload a chest X-ray and the app gives the chance of pneumonia. It uses the model from [pneumonia-classifier](https://github.com/Mubydeji/pneumonia-classifier). It is a learning project, not a medical tool.

**Try it:** [pneumonia-classifier-app.onrender.com](https://pneumonia-classifier-app.onrender.com)

The free hosting sleeps after 15 minutes without use. The next visit can take 30 to 60 seconds while it wakes and downloads the model (214 MB).

## How it works

The page sends the image to a FastAPI server on Render. The server runs a ResNet-50 model, stored on Hugging Face, and returns the chance, the cut-off and the label.

## Run it

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

export MODEL_REPO_ID="muby26/chest-xray-pneumonia-resnet50"
export MODEL_FILENAME="resnet50_pneumonia.pt"

uvicorn app.main:app --reload
```

Then open `http://localhost:8000`.

## Run it with Docker

```bash
docker build -t pneumonia-app .
docker run -p 8080:8080 \
  -e MODEL_REPO_ID="muby26/chest-xray-pneumonia-resnet50" \
  -e MODEL_FILENAME="resnet50_pneumonia.pt" \
  pneumonia-app
```

Then open `http://localhost:8080`.

## Put it online with Render

1. On Render, choose New, then Web Service, and connect this repo.
2. Render finds the `Dockerfile`. Choose the Free plan.
3. Add `MODEL_REPO_ID` and `MODEL_FILENAME` with the values above.
4. Click Create Web Service. Render rebuilds after each push to `main`.

## Limits

The model was trained and tested on X-rays from one hospital. It is untested on other machines or patients.
