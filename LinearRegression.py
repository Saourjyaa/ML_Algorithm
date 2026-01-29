import pandas as pd 
import matplotlib.pyplot as plt

data=pd.read_csv('test.csv')
# ploting the data
# plt.scatter(data.x, data.y)
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('Data Plot')
# plt.show()

def gradient_descent(m_now, b_now, points, L):
    m_gradient=0
    b_gradient=0

    n=len(points)

    # writing the code for the partial derivatives
    for i in range(n):
        X=points.iloc[i].x
        Y=points.iloc[i].y

        m_gradient += -(2/n)*X*(Y-(m_now*X+b_now))
        b_gradient += -(2/n)*(Y-(m_now*X+b_now))

    m=m_now - m_gradient*L
    b=b_now - b_gradient*L 
    return m,b

m=0
b=0
L=0.0001
epochs=1

for i in range(epochs):
    if i%50==0:
        print(f"Epoch: {i}")
    m,b=gradient_descent(m,b,data,L)

print(m,b)

plt.scatter(data.x, data.y, color="blue")
plt.plot(list(range (0,100)),[m*x+b for x in range(0,100)], color="red")
plt.show()