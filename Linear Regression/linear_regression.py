import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# hours of study
X = np.array([1,3,6,8,3,6,2,6,1]).reshape(-1,1)

# test result
y = np.array([21, 37, 78, 98, 43, 82, 31, 81, 19])

# flattening features
x = X.flatten()

x_mean = np.mean(X)
y_mean = np.mean(y)

def slope():
    global m
    nume = np.sum((x-x_mean)*(y-y_mean))
    deno = np.sum((x-x_mean)**2)
    m = (nume/deno)

    
def intercept():
    global c
    c = (y_mean-m*x_mean)

slope()
intercept()
print(m)
print(c)

# line method
y_line_predict = m*x+c

print("The expected equation of the line is {}, without using linear regression".format(y_line_predict))

# linear regression object
lr_model = LinearRegression()

# training the model
lr_model.fit(X, y)

# predicting
y_lr_predict = lr_model.predict(X)

plt.scatter(X, y, label="Actual Data", color = "blue")
plt.plot(X, y_lr_predict, label="with lr", color = "green")
plt.plot(X, y_line_predict, label="without lr", color = "red")
plt.xlabel("Hours of study")
plt.ylabel("Test Score")
plt.legend()
plt.show()