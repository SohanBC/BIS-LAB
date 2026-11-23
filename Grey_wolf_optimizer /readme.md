RESEARCH PAPER: 
https://ieeexplore.ieee.org/document/11329864

PROBLEM STATEMENT:  
Students' academic performance depends on factors such as attendance, study hours, assignment marks, and internal examination marks. Traditional evaluation methods may not effectively identify the optimal combination of these factors. Therefore, Grey Wolf Optimizer (GWO) is used to optimize the weights assigned to these factors to maximize the predicted student performance score and identify students who may be at academic risk.

IMPLEMENTATION CODE:  
``` py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. SAMPLE DATASET GENERATION
# ==========================================
# Setting seed for reproducible results
#np.random.seed(42)
num_students = 50

# Features normalized to a 0-100 scale:
# [Attendance (%), Study Hours (scaled 0-100), Assignment Marks, Internal Exam Marks]
attendance = np.random.uniform(55, 100, num_students)
study_hours_raw = np.random.uniform(1, 6, num_students)       # 1 to 6 hours/day
study_hours_norm = (study_hours_raw / 6.0) * 100              # Scaled to 100
assignments = np.random.uniform(50, 100, num_students)
internals = np.random.uniform(45, 98, num_students)

# Combine into feature matrix X
X = np.column_stack((attendance, study_hours_norm, assignments, internals))
feature_names = ['Attendance', 'Study Hours', 'Assignments', 'Internal Marks']

# Ground-truth Target Final Score (with slight real-world noise)
# True underlying importance: Internals (0.40), Assignments (0.25), Attendance (0.20), Study Hours (0.15)
true_weights = np.array([0.20, 0.15, 0.25, 0.40])
y_actual = np.dot(X, true_weights) + np.random.normal(0, 1.5, num_students)
y_actual = np.clip(y_actual, 0, 100)

# ==========================================
# 2. OBJECTIVE FUNCTION (FITNESS)
# ==========================================
def fitness_function(weights):
    """
    Normalizes candidate weights so they sum to 1, computes predicted scores,
    and returns the Mean Squared Error (MSE) against actual performance.
    Lower fitness = better optimization.
    """
    # Ensure positive weights and normalize to sum to 1
    w = np.maximum(weights, 0.01)
    w = w / np.sum(w)
    
    y_pred = np.dot(X, w)
    mse = np.mean((y_actual - y_pred) ** 2)
    return mse

# ==========================================
# 3. GREY WOLF OPTIMIZER (GWO)
# ==========================================
def grey_wolf_optimizer(obj_func, dim=4, search_agents=25, max_iter=60, lb=0.05, ub=0.60):
    # Initialize Alpha, Beta, and Delta wolves
    Alpha_pos = np.zeros(dim)
    Alpha_score = float("inf")

    Beta_pos = np.zeros(dim)
    Beta_score = float("inf")

    Delta_pos = np.zeros(dim)
    Delta_score = float("inf")

    # Initialize positions of search agents
    Positions = np.random.uniform(lb, ub, (search_agents, dim))
    convergence_curve = []

    for l in range(max_iter):
        for i in range(search_agents):
            # Boundary checking
            Positions[i, :] = np.clip(Positions[i, :], lb, ub)
            
            # Calculate objective function for each search agent
            fitness = obj_func(Positions[i, :])

            # Update Alpha, Beta, and Delta
            if fitness < Alpha_score:
                Delta_score = Beta_score
                Delta_pos = Beta_pos.copy()
                Beta_score = Alpha_score
                Beta_pos = Alpha_pos.copy()
                Alpha_score = fitness
                Alpha_pos = Positions[i, :].copy()
            elif fitness < Beta_score:
                Delta_score = Beta_score
                Delta_pos = Beta_pos.copy()
                Beta_score = fitness
                Beta_pos = Positions[i, :].copy()
            elif fitness < Delta_score:
                Delta_score = fitness
                Delta_pos = Positions[i, :].copy()

        # 'a' decreases linearly from 2 to 0
        a = 2 - l * (2 / max_iter)

        # Update position of all search agents
        for i in range(search_agents):
            for j in range(dim):
                # Alpha guidance
                r1, r2 = np.random.random(), np.random.random()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * Alpha_pos[j] - Positions[i, j])
                X1 = Alpha_pos[j] - A1 * D_alpha

                # Beta guidance
                r1, r2 = np.random.random(), np.random.random()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * Beta_pos[j] - Positions[i, j])
                X2 = Beta_pos[j] - A2 * D_beta

                # Delta guidance
                r1, r2 = np.random.random(), np.random.random()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * Delta_pos[j] - Positions[i, j])
                X3 = Delta_pos[j] - A3 * D_delta

                # Position update
                Positions[i, j] = (X1 + X2 + X3) / 3.0

        convergence_curve.append(Alpha_score)

    # Normalize final optimal weights so they sum to 1.0
    optimal_weights = Alpha_pos / np.sum(Alpha_pos)
    return optimal_weights, Alpha_score, convergence_curve

# Run GWO
optimal_weights, best_mse, convergence = grey_wolf_optimizer(fitness_function)

# ==========================================
# 4. RISK CLASSIFICATION & OUTPUT DISPLAY
# ==========================================
predicted_scores = np.dot(X, optimal_weights)
risk_threshold = 65.0  # Students scoring below 65 are flagged "At-Risk"
risk_status = ["AT-RISK" if score < risk_threshold else "Safe" for score in predicted_scores]

# Create summary DataFrame
df_results = pd.DataFrame({
    'Student_ID': [f"STU_{i+1:02d}" for i in range(num_students)],
    'Attendance(%)': np.round(attendance, 1),
    'Study_Hrs/Day': np.round(study_hours_raw, 1),
    'Assignments': np.round(assignments, 1),
    'Internals': np.round(internals, 1),
    'GWO_Pred_Score': np.round(predicted_scores, 2),
    'Academic_Status': risk_status
})

print("="*60)
print("GREY WOLF OPTIMIZER (GWO) - OPTIMAL FACTOR WEIGHTS")
print("="*60)
for name, weight in zip(feature_names, optimal_weights):
    print(f"  {name:<18}: {weight:.4f} ({weight*100:.2f}%)")
print(f"\nFinal Prediction MSE  : {best_mse:.4f}")
print(f"At-Risk Threshold     : < {risk_threshold}")
print(f"Total At-Risk Students: {risk_status.count('AT-RISK')} / {num_students}")
print("="*60)

print("\nSAMPLE STUDENT PREDICTIONS (First 10 Students):")
print(df_results.head(10).to_string(index=False))

# ==========================================
# 5. TWO KEY VISUALIZATION GRAPHS
# ==========================================
plt.figure(figsize=(14, 5.5))

# --- GRAPH 1: GWO Convergence Curve ---
plt.subplot(1, 2, 1)
plt.plot(range(1, len(convergence) + 1), convergence, color='#1f77b4', linewidth=2.5, marker='o', markersize=3)
plt.title('Graph 1: GWO Convergence Curve (Error Minimization)', fontsize=12, fontweight='bold')
plt.xlabel('Iteration Number', fontsize=11)
plt.ylabel('Fitness Value (Mean Squared Error)', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

# --- GRAPH 2: Student Performance & Academic Risk Classification ---
plt.subplot(1, 2, 2)
colors = ['#d62728' if status == 'AT-RISK' else '#2ca02c' for status in risk_status]
plt.scatter(range(1, num_students + 1), predicted_scores, c=colors, s=70, alpha=0.85, edgecolors='black')
plt.axhline(y=risk_threshold, color='black', linestyle='--', linewidth=1.5, label=f'Risk Threshold ({risk_threshold})')

# Custom legend for scatter colors
plt.scatter([], [], c='#2ca02c', s=70, edgecolors='black', label='Safe Student')
plt.scatter([], [], c='#d62728', s=70, edgecolors='black', label='At-Risk Student')

plt.title('Graph 2: Predicted Student Scores & Risk Identification', fontsize=12, fontweight='bold')
plt.xlabel('Student Index', fontsize=11)
plt.ylabel('Optimized Performance Score', fontsize=11)
plt.ylim(40, 105)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()


```

<img width="1128" height="547" alt="image" src="https://github.com/user-attachments/assets/9b52046e-4d8d-4742-9e6f-d41bb85e3fe0" />
<img width="1389" height="540" alt="image" src="https://github.com/user-attachments/assets/62399965-eaf9-4135-a0e4-84d6079d7d0e" />

