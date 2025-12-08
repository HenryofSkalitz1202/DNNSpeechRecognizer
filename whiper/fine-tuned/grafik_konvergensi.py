import matplotlib.pyplot as plt
import numpy as np

# file ini dibuat untuk memvisualisasikan grafik konvergensi training dan validation loss serta metrik evaluasi WER dan CER yang tidak digambarkan pada notebook training
# data yang digunakan diambil dari hasil training model Whisper dengan LoRA pada notebook training_finetune_whisper_lora.ipynb

epochs = [1, 2, 3, 4, 5]

train_loss = [1.1093, 0.4446, 0.2780, 0.1187, 0.0717]
val_loss = [0.7021, 0.5498, 0.5078, 0.4994, 0.5013]

wer_score = [55.73, 36.54, 36.69, 36.69, 36.03]
cer_score = [17.38, 10.44, 9.59, 10.02, 9.13]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Grafik Konvergensi Fine-Tuning Whisper (LoRA)', fontsize=16)

ax1.plot(epochs, train_loss, label='Training Loss', marker='o', linestyle='-', color='blue')
ax1.plot(epochs, val_loss, label='Validation Loss', marker='o', linestyle='--', color='orange')

ax1.set_title('Training vs Validation Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss Value')
ax1.set_xticks(epochs)
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend()

last_val_loss = val_loss[-1]
ax1.annotate(f'{last_val_loss:.4f}', 
             xy=(epochs[-1], last_val_loss), 
             xytext=(0, 10), textcoords='offset points', ha='center')


ax2.plot(epochs, wer_score, label='WER (Word Error Rate)', marker='s', linestyle='-', color='red')
ax2.plot(epochs, cer_score, label='CER (Character Error Rate)', marker='^', linestyle='-', color='green')

ax2.set_title('Evaluation Metrics')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Error Rate (%)')
ax2.set_xticks(epochs)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend()

last_wer = wer_score[-1]
ax2.annotate(f'{last_wer:.2f}%', 
             xy=(epochs[-1], last_wer), 
             xytext=(0, 10), textcoords='offset points', ha='center', color='red', fontweight='bold')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

plt.savefig('grafik_konvergensi_whisper.png', dpi=300)