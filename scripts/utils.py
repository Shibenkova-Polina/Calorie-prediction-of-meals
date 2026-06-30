import os
import random

import numpy as np

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torchmetrics
import timm
from transformers import AutoModel, AutoTokenizer
from functools import partial 
import matplotlib.pyplot as plt

from scripts.dataset import CalorieDataset, collate_fn, get_transforms

def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

def set_requires_grad(module: nn.Module, unfreeze_pattern="", verbose=False):
    """
    Управление заморозкой/разморозкой слоёв
    """
    if len(unfreeze_pattern) == 0:
        for _, param in module.named_parameters():
            param.requires_grad = False
        return
    
    patterns = unfreeze_pattern.split("|")
    
    for name, param in module.named_parameters():
        if any([name.startswith(p) for p in patterns]):
            param.requires_grad = True
            if verbose:
                print(f"Разморожен слой: {name}")
        else:
            param.requires_grad = False


class CalorieModel(nn.Module):
    """
    Мультимодальная модель для предсказания калорийности блюд
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0
        )
        
        # Проекционные слои
        self.text_projection = nn.Linear(
            self.text_model.config.hidden_size, 
            config.HIDDEN_DIM
        )
        self.image_projection = nn.Linear(
            self.image_model.num_features, 
            config.HIDDEN_DIM
        )
        self.mass_projection = nn.Linear(
            config.MASS_DIM,
            config.HIDDEN_DIM // 4
        )

        # Регрессия
        self.regressor = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM * 2 + config.HIDDEN_DIM // 4, config.HIDDEN_DIM // 2),
            nn.LayerNorm(config.HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM // 2, config.HIDDEN_DIM // 4),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM // 4, 1)
        )

    def forward(self, input_ids, attention_mask, image, mass=None):
        # Извлечение признаков
        text_features = self.text_model(input_ids, attention_mask).last_hidden_state[:, 0, :]
        image_features = self.image_model(image)
        
        # Проекция в общее пространство
        text_emb = self.text_projection(text_features)
        image_emb = self.image_projection(image_features)
        mass_emb = self.mass_projection(mass)
        
        # Конкатенация текста и изображения
        fused_emb = torch.cat([text_emb, image_emb, mass_emb], dim=1)
        
        # Регрессия
        logits = self.regressor(fused_emb)
        
        return logits.squeeze(-1)  # Убираем последнюю размерность (1)
    

def train(config, device):
    """
    Функция обучения модели
    """
    seed_everything(config.SEED)
    
    # Инициализация модели
    model = CalorieModel(config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
    
    # Разморозка слоёв
    set_requires_grad(
        model.text_model,
        unfreeze_pattern=config.TEXT_MODEL_UNFREEZE,
        verbose=True
    )
    set_requires_grad(
        model.image_model,
        unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE,
        verbose=True
    )
    
    # Оптимизатор с разными LR
    optimizer = AdamW([
        {"params": model.text_model.parameters(), "lr": config.TEXT_LR, "weight_decay": config.WEIGHT_DECAY},
        {"params": model.image_model.parameters(), "lr": config.IMAGE_LR, "weight_decay": config.WEIGHT_DECAY},
        {"params": model.text_projection.parameters(), "lr": config.REGRESSOR_LR, "weight_decay": config.WEIGHT_DECAY},
        {"params": model.image_projection.parameters(), "lr": config.REGRESSOR_LR, "weight_decay": config.WEIGHT_DECAY},
        {"params": model.regressor.parameters(), "lr": config.REGRESSOR_LR, "weight_decay": config.WEIGHT_DECAY},
        {"params": model.mass_projection.parameters(), "lr": config.REGRESSOR_LR, "weight_decay": config.WEIGHT_DECAY}
    ])

        
    # Loss для регрессии (MAE)
    criterion = nn.L1Loss()
    
    # Загрузка данных
    transforms = get_transforms(config, ds_type="train")
    val_transforms = get_transforms(config, ds_type="test")
    
    train_dataset = CalorieDataset(config, transforms, ds_type="train")
    val_dataset = CalorieDataset(config, val_transforms, ds_type="test")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )
    
    # Метрики
    mae_metric = torchmetrics.MeanAbsoluteError().to(device)
    best_mae = float('inf')
    train_losses = []
    val_maes = []
    
    print("Обучение начато...")
    print(f"Количество тренировочных примеров: {len(train_dataset)}")
    print(f"Количество валидационных примеров: {len(val_dataset)}")

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
    
        for batch in train_loader:
            # Подготовка данных
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'mass': batch['mass'].to(device)
            }
            label = batch['label'].to(device)
            
            # Forward
            optimizer.zero_grad()
            predictions = model(**inputs)
            loss = criterion(predictions, label)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Обновление метрики
            mae_metric(predictions, label)
    
        # Валидация
        avg_loss = total_loss / len(train_loader)

        train_mae = mae_metric.compute().cpu().numpy()
        train_losses.append(avg_loss)

        val_mae = validate(model, val_loader, device, mae_metric)
        val_maes.append(val_mae)

        mae_metric.reset()

        print(
            f"Epoch {epoch+1}/{config.EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Val MAE: {val_mae:.4f}"
        )
    
        # Сохранение лучшей модели
        if val_mae < best_mae:
            print(f"Новая лучшая модель, epoch: {epoch+1}")
            best_mae = val_mae
            torch.save(model.state_dict(), config.SAVE_PATH)

    print(f"Обучение завершено. Лучший Val MAE: {best_mae:.4f}")

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, marker="o", label="Train Loss")
    plt.title("Train Loss по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_maes, marker="s", color="orange", label="Val MAE")
    plt.title("Val MAE по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("MAE")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()

def validate(model, val_loader, device, metric):
    """
    Функция валидации модели
    """
    model.eval()
    
    with torch.no_grad():
        for batch in val_loader:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'mass': batch['mass'].to(device)
            }
            labels = batch['label'].to(device)
            
            predictions = model(**inputs)
            metric(predictions, labels)
    
    return metric.compute().cpu().numpy()

def predict(model, dataloader, device):
    """
    Функция для инференса модели
    """
    model.eval()
    predictions = []
    labels = []
    dish_ids = []
    
    with torch.no_grad():
        for batch in dataloader:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'mass': batch['mass'].to(device)
            }
            labels.extend(batch['label'].cpu().numpy().tolist())
            dish_ids.extend(batch['dish_ids'])
            
            preds = model(**inputs)
            predictions.extend(preds.cpu().numpy().tolist())
    
    return predictions, labels, dish_ids