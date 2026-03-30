# ⚽ Football Detection Platform

YOLOv8 + Supervision pipeline phát hiện cầu thủ, thủ môn, trọng tài, bóng và tính thời gian cầm bóng theo đội. Kèm Streamlit web app 3 role.

## Cấu trúc

```
football-detection/
├── pipeline.py              # Toàn bộ logic detect/track/homography/possession
├── app.py                   # Streamlit web app (gọi pipeline.py thật)
├── db.py                    # SQLite helpers (auth, hyperparams, upload logs)
├── requirements.txt
└── Football_Detection.ipynb # Notebook: train → load → run app
```

## Luồng hoạt động

```
Notebook (Colab)
  │
  ├─ [1] Cài đặt packages
  ├─ [2] Train YOLOv8 detect + pose models
  ├─ [3] Load models từ Roboflow
  ├─ [4] Test single frame  (gọi pipeline.process_frame)
  ├─ [5] Full video batch   (gọi pipeline.process_video)
  └─ [6] Streamlit App
        ├─ git clone repo này về /content/football-detection
        ├─ Pickle models ra /content/football_models.pkl
        ├─ streamlit run app.py (đọc pickle → gọi pipeline thật)
        └─ cloudflared tunnel → public URL
```

## Tại sao chia file?

| File | Trách nhiệm |
|------|-------------|
| `pipeline.py` | Thuần logic CV — không phụ thuộc Streamlit |
| `app.py` | Thuần UI — gọi `pipeline.py`, không chứa CV code |
| `db.py` | Thuần data — độc lập hoàn toàn |

→ Dễ test từng phần, dễ thay model mới mà không sửa UI.

## Chạy trên Colab

Mở `Football_Detection.ipynb` trên Google Colab và chạy theo thứ tự từng cell.

Cần có:
- `HF_TOKEN` và `ROBOFLOW_API_KEY` trong Colab Secrets
- GPU runtime (T4 trở lên)

## Accounts mặc định

| Username | Password | Role |
|----------|----------|------|
| admin | admin123 | Admin |
| datascientist | ds123 | Data Scientist |
| user1 | user123 | User |

## Hyperparameters

Được lưu trong SQLite, chỉnh qua web UI (role datascientist), sync về notebook:

```python
from db import get_hyperparams
params = get_hyperparams()
```

| Key | Default | Mô tả |
|-----|---------|-------|
| `CONF_DETECT` | 0.3 | Detection confidence |
| `NMS_THRESHOLD` | 0.5 | Non-max suppression IoU |
| `BALL_PAD_PX` | 10 | Padding box bóng |
| `CONF_THRESHOLD` | 0.5 | Keypoint confidence cho homography |
| `RANSAC_THRESHOLD` | 5.0 | RANSAC reprojection error (px) |
| `HOMOGRAPHY_HISTORY` | 5 | Temporal smoothing window |
| `POSSESSION_THRESHOLD` | 250.0 | Khoảng cách pitch tối đa để tính possession |
| `STRIDE` | 30 | Frame stride khi train team classifier |
