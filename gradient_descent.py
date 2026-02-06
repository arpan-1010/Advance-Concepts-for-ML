import pandas as pd
import numpy as np

data = pd.read_csv('advertising.csv')

import warnings
warnings.filterwarnings('ignore')

X = data[['TV', 'Radio', 'Newspaper']]
Y = data['Sales']

Y = np.array((Y - Y.mean()) / Y.std())
X = X.apply(lambda rec: (rec - rec.mean()) / rec.std(), axis=0)

import random
def initialize( dim ) :
    np.random.seed(seed = 42)
    random.seed(42)
    w = random.random()
    b = np.random.rand( dim )
    return w, b

b, w = initialize( 3 )
print("Bias: ", b)
print("Weights: ", w)

def predict_Y( b, w, X ) :
    return b + np.matmul(X, w)

b, w = initialize( 3 )
Y_hat = predict_Y( b, w, X )
print( Y_hat[0:10] )

import math

def get_cost( Y, Y_hat ) :
    Y_resid = Y - Y_hat
    return np.sum(np.matmul(Y_resid.T, Y_resid)) / len(Y_resid)

b, w = initialize( 3 )
Y_hat = predict_Y( b, w, X )
print(get_cost( Y, Y_hat ))

def update_beta( x, y, y_hat, b_0, w_0, learning_rate) :
    db = (np.sum(y_hat - y) * 2) / len(y)
    dw = (np.dot((y_hat - y), x) * 2) / len(y)
    b_1 = b_0 - learning_rate * db
    w_1 = w_0 - learning_rate * dw
    return b_1, w_1

b, w = initialize( 3 )
print("After Initialization - Bias : ", b, "Weights : ", w)
Y_hat = predict_Y( b, w, X )
b, w = update_beta(X, Y, Y_hat, b, w, 0.01)
print("After first update : Bias : ", b, "Weights : ", w)

def run_gd(X, Y, alpha = 0.01, num_itr = 100) :
    b, w = initialize(X.shape[1])
    iter_num = 0
    gd_iterations_df = pd.DataFrame(columns = ['Iteration', 'Cost'])
    result_index = 0
    for each_iter in range(num_itr) :
        Y_hat = predict_Y( b, w, X )
        this_cost = get_cost( Y, Y_hat )
        perv_b = b
        prev_w = w
        b, w = update_beta( X, Y, Y_hat, b, w, alpha )
        if(iter_num % 10 == 0):
            gd_iterations_df.loc[result_index] = [iter_num, this_cost]
            result_index += 1
        iter_num += 1
    print("Final estimate of b & w : ", b, w)
    return gd_iterations_df, b, w

gd_iterations_df, b, w = run_gd( X, Y, alpha = 0.001, num_itr = 2000 )
print(gd_iterations_df[0:10])

import matplotlib.pyplot as plt

plt.plot(gd_iterations_df['Iteration'], gd_iterations_df['Cost'])
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.show()