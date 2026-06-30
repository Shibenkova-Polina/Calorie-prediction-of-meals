import os
import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import AutoTokenizer

class CalorieDataset(Dataset):
    """
    Датасет для предсказания калорийности блюд
    """
    
    def __init__(self, config, transforms, ds_type="train"):
        self.config = config
        self.df = pd.read_csv(config.DISH_CSV_PATH)
        
        # Фильтруем по split
        self.df = self.df[self.df["split"] == ds_type].reset_index(drop=True)
        
        # Загружаем ингредиенты и создаём словарь для замены ID на названия
        self.ingredients_df = pd.read_csv(config.INGREDIENTS_CSV_PATH)
        self.ingr_dict = dict(zip(
            self.ingredients_df["id"].astype(str),
            self.ingredients_df["ingr"]
        ))
        
        # Преобразуем ингредиенты в текстовый вид
        self.df["ingredients_text"] = self.df["ingredients"].apply(
            self._ingredients_to_text
        )
        
        # Получаем конфигурацию изображения
        self.image_cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
        self.transforms = transforms

    def _ingredients_to_text(self, ingredients_str):
        """
        Преобразует строку с ID ингредиентов в текст
        Пример: "ingr_0000000122;ingr_0000000026" => "salmon, zucchini"
        """
        if pd.isna(ingredients_str) or ingredients_str == "":
            return ""
        
        ingr_ids = ingredients_str.split(";")
        ingr_names = []
        
        for ingr_id in ingr_ids:
            # Извлекаем числовой ID
            if ingr_id.startswith("ingr_"):
                num_id = ingr_id.replace("ingr_", "")
                # Удаляем ведущие нули
                num_id = str(int(num_id))
                if num_id in self.ingr_dict:
                    ingr_names.append(self.ingr_dict[num_id])
        
        return ", ".join(ingr_names)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Текст: список ингредиентов
        text = row["ingredients_text"]
        # Целевая переменная: калории
        calories = float(row["total_calories"])
        mass = float(row["total_mass"])
        
        # Загрузка изображения
        dish_id = row["dish_id"]
        img_path = os.path.join(self.config.IMAGES_PATH, str(dish_id), "rgb.png")
        
        try:
            image = Image.open(img_path).convert("RGB")
            image = np.array(image)
        except FileNotFoundError:
            # Если изображение отсутствует, создаём случайный тензор
            image = np.random.randint(
                0, 255,
                (*self.image_cfg.input_size[1:], self.image_cfg.input_size[0]),
                dtype=np.uint8
            )
        
        # Применяем аугментации
        image = self.transforms(image=image)["image"]
        
        return {
            "label": calories,
            "mass": mass,
            "image": image,
            "text": text,
            "dish_id": dish_id
        }

def collate_fn(batch, tokenizer):
    """
    Функция для сборки батча
    """
    texts = [item["text"] for item in batch]
    images = torch.stack([item["image"] for item in batch])
    labels = torch.FloatTensor([item["label"] for item in batch])
    masses = torch.FloatTensor([item["mass"] for item in batch]).unsqueeze(1)
    dish_ids = [item["dish_id"] for item in batch]
    
    # Токенизация текста
    tokenized_input = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True
    )
    
    return {
        "label": labels,
        "mass": masses,
        "image": images,
        "input_ids": tokenized_input["input_ids"],
        "attention_mask": tokenized_input["attention_mask"],
        "dish_ids": dish_ids
    }

def get_transforms(config, ds_type="train"):
    """
    Возвращает аугментации для изображений
    """
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    
    if ds_type == "train":
        transforms = A.Compose([
            A.SmallestMaxSize(
                max_size=max(cfg.input_size[1], cfg.input_size[2]), 
                p=1.0
            ),
            A.RandomCrop(
                height=cfg.input_size[1], 
                width=cfg.input_size[2], 
                p=1.0
            ),
            A.Affine(
                scale=(0.8, 1.2),
                rotate=(-15, 15),
                translate_percent=(-0.1, 0.1),
                shear=(-10, 10),
                fill=0,
                p=0.8
            ),
            A.CoarseDropout(
                num_holes_range=(2, 8),
                hole_height_range=(
                    int(0.07 * cfg.input_size[1]),
                    int(0.15 * cfg.input_size[1])
                ),
                hole_width_range=(
                    int(0.1 * cfg.input_size[2]),
                    int(0.15 * cfg.input_size[2])
                ),
                fill=0,
                p=0.5
            ),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.7
            ),
            A.Normalize(mean=cfg.mean, std=cfg.std),
            ToTensorV2(p=1.0)
        ], seed=config.SEED)
    else:
        transforms = A.Compose([
            A.SmallestMaxSize(
                max_size=max(cfg.input_size[1], cfg.input_size[2]), 
                p=1.0
            ),
            A.CenterCrop(
                height=cfg.input_size[1], 
                width=cfg.input_size[2], 
                p=1.0
            ),
            A.Normalize(mean=cfg.mean, std=cfg.std),
            ToTensorV2(p=1.0)
        ], seed=config.SEED)
    
    return transforms