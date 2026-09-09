# 🍕 Dominos – Predictive Purchase Order System

## 📌 Project Overview

The **Dominos – Predictive Purchase Order System** is a machine learning project designed to forecast future pizza sales and estimate ingredient requirements.

The system analyzes historical pizza sales data, creates time-based and lag-based features, compares multiple machine learning models, selects the best-performing model using **MAE**, tunes the model using **GridSearchCV**, and generates future sales predictions to support inventory and purchase planning.

---

## 🎯 Objectives

- Analyze historical pizza sales data.
- Perform data preprocessing and cleaning.
- Create time-series features and lag features.
- Forecast future pizza demand.
- Compare multiple machine learning regression models.
- Select the best model using **TimeSeriesSplit** and **Mean Absolute Error (MAE)**.
- Optimize the selected model using **GridSearchCV**.
- Generate future pizza sales predictions.
- Estimate ingredient requirements based on predicted demand.
- Support inventory and purchase-order planning.

---

## 🔄 Project Workflow

```text
Raw Pizza Sales Data
        ↓
Data Preprocessing
        ↓
Daily Sales Aggregation
        ↓
Feature Engineering
        ↓
Time-Based + Lag Features
        ↓
Model Comparison
        ↓
TimeSeriesSplit + MAE
        ↓
Best Model Selection
        ↓
Hyperparameter Tuning
        ↓
GridSearchCV
        ↓
Final Model
        ↓
Future Sales Prediction
        ↓
Ingredient Requirement Planning
