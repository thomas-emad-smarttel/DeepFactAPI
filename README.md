# Face Verification API

This is a FastAPI project that verifies if two faces match using DeepFace.

## 🚀 Endpoints

* `POST /face-detection`
  Upload two images (`img1` and `img2`) to verify if they belong to the same person.

---

## 🛠 Installation (Development)

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

---

## 🏭 Production Setup (Gunicorn + systemd)

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install gunicorn
```

---

### 2. Test Gunicorn locally

```bash
venv/bin/gunicorn -k uvicorn.workers.UvicornWorker -w 4 app:app
```

---

### 3. Create systemd service

```bash
sudo nano /etc/systemd/system/face-api.service
```

Paste this:

```ini
[Unit]
Description=Face Verification API
After=network.target

[Service]
User=ubuntu
Group=www-data
WorkingDirectory=/path/to/your/project
Environment="PATH=/path/to/your/project/venv/bin"

ExecStart=/path/to/your/project/venv/bin/gunicorn \
    -k uvicorn.workers.UvicornWorker \
    -w 4 \
    --bind 0.0.0.0:7500 \
    --timeout 120 \
    app:app

Restart=always

[Install]
WantedBy=multi-user.target
```

---

### 4. Start the service

```bash
sudo systemctl daemon-reexec
sudo systemctl daemon-reload

sudo systemctl enable face-api
sudo systemctl start face-api
```

---

### 5. Check status

```bash
sudo systemctl status face-api
```

---

### 6. View logs

```bash
journalctl -u face-api -f
```