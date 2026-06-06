import os

print("====================================================")
print("   LAUNCHING PINN BLACK-SCHOLES PRICING ENGINE      ")
print("====================================================\n")

# Step 1: Run Training
print("Step 1: Running Model Training Pipeline...")
os.system("python train.py")

# Step 2: Run Visualization and Metrics
print("\nStep 2: Processing Saved State Tensors and Visualizing...")
os.system("python visualize.py")

print("\n====================================================")
print("       PROJECT EXECUTION COMPLETE SUCCESSFULLY       ")
print("====================================================")