import gurobipy as gp
from gurobipy import GRB

# Create model
model = gp.Model("GreenEnergyCapacity")

# Decision variables: solar and wind capacities (must be integers)
x = model.addVar(vtype=GRB.INTEGER, name="solar_capacity")
y = model.addVar(vtype=GRB.INTEGER, name="wind_capacity")

# Set objective: minimize total cost = 50*x + 60*y
model.setObjective(50*x + 60*y, GRB.MINIMIZE)

# Constraints
model.addConstr(x + y >= 1000, "min_combined_capacity")
model.addConstr(3*x - y <= 500, "project_requirement")

# Non-negativity constraints (implicit in default lb=0)

# Optimize
model.optimize()

# Print final objective value
if model.status == GRB.OPTIMAL:
    print(f"Final Objective: {int(model.ObjVal)}")
else:
    print("No optimal solution found")