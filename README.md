✅ 使用說明
▶️ 終端機執行：

python augment_yolo_dataset.py your_dataset/
your_dataset/ 是你放 .png 和 .txt 檔案的資料夾

✅ 輸出內容：
擴充結果會自動放在：

augmented/
├── images/
│   ├── 001_flip.png
│   ├── 001_cj.png
│   └── ...
├── labels/
│   ├── 001_flip.txt
│   ├── 001_cj.txt
│   └── ...
