import gurobipy as gp
from gurobipy import GRB

try:
    # 创建一个模型
    m = gp.Model("test_model")
    
    # 创建变量 x 和 y
    x = m.addVar(name="x")
    y = m.addVar(name="y")
    
    # 设置目标：最大化 x + y
    m.setObjective(x + y, GRB.MAXIMIZE)
    
    # 添加约束：x + 2y <= 4
    m.addConstr(x + 2 * y <= 4, "c0")
    
    # 求解
    m.optimize()
    
    # 输出结果
    print(f"如果你看到这句话，说明安装成功了！最优解 x={x.x}, y={y.x}")

except gp.GurobiError as e:
    print(f"Gurobi 报错: {e}")
except AttributeError:
    print("许可证可能未正确配置。")