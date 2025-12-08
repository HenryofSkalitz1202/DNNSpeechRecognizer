# Pembangunan Model Pengenal Ucapan untuk Bahasa Daerah (Bahasa Jawa)
> Tugas Besar IF4071 Pemrosesan Ucapan

## Cara Menjalankan (Reproduce)
### Skenario 1: Fine-Tuning Whisper
Pendekatan ini menggunakan LoRA (Low-Rank Adaptation) pada model openai/whisper-small.

1. Buka folder `whisper/fine-tuned`.
2. Jalankan notebook Fine-Tuning `lora_whisper_jawa.ipynb`.
3. Konfigurasi Hyperparameter (sudah diset di dalam notebook):
    - Model: `openai/whisper-small`
    - LoRA Config: `r=32`, `alpha=64`, `dropout=0.05`
    - Target Modules: `q_proj`, `v_proj`
    - Epochs: 5
    - Learning Rate: 0.001
4. Jalankan semua sel (`Run All`). Proses ini akan memuat dataset, melatih adapter LoRA, dan menyimpan model.

### Skenario 2: Training Whisper from Scratch

1. Buka folder `whisper/from_scratch`.
2. Jalankan notebook From Scratch `train.ipynb`.
3. Note: Memerlukan resource komputasi tinggi. Pada laporan, eksperimen ini menghasilkan WER 100% karena keterbatasan data (~3 jam).

### Skenario 3: Model LAS (Listen, Attend, Spell)

1. Buka folder `las/`.
2. Jalankan notebook implementasi LAS `las-scratch.ipynb`.
3. Konfigurasi Arsitektur:
    - Listener (Encoder): Pyramidal BiLSTM (3 layer).
    - Speller (Decoder): LSTMCell dengan Attention Mechanism.
    - Embedding: 256 dim.
4. Jalankan pelatihan selama 20 epoch (default).

## Skrip Evaluasi
Evaluasi dilakukan secara otomatis di akhir setiap notebook pelatihan menggunakan metrik WER (Word Error Rate) dan CER (Character Error Rate). Untuk menjalankan evaluasi ulang pada model yang sudah disimpan:

1. Pastikan model checkpoint tersedia.
2. Jalankan bagian Evaluation/Inference di bagian bawah notebook terkait.
3. Skrip akan men-generate prediksi dari data `Test Set` dan membandingkannya dengan ground truth.

## Kontributor
* Ibrahim Ihsan Rasyid (13522018)
* Sa'ad Abdul Hakim (13522092)
* Rayhan Fadhlan Azka (13522095)
* Ellijah Darrelshane Suryanegara (13522097)
* Rayendra Althaf Taraka Noor (13522107)