import numpy as np 
import math 
import time
import matplotlib.pyplot as plt
plt.style.use("dark_background")

from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split


california_data=fetch_california_housing(as_frame=True)
x_reg = california_data.data.to_numpy()
y_reg=california_data.target.to_numpy().reshape(-1,1)

cancer_data=load_breast_cancer(as_frame=True)

x_cls =cancer_data.data.to_numpy()
y_cls=cancer_data.target.to_numpy().reshape(-1,1) 
# ==========================================
# 2. Phase 1: Partitioning & Anti-Leakage Scaling
# ==========================================
x_train , x_temp , y_train , y_temp=train_test_split(x_reg,y_reg ,test_size=0.3 , random_state=42)
x_val,x_test ,y_val,y_test=train_test_split(x_temp,y_temp,test_size=0.5,random_state=42)
# Anti-Leakage Standardization (Z-Score)

mu_train=np.mean(x_train,axis=0)
sigma_train=np.std(x_train,axis=0)

# Standardization using ONLY train parameters
x_train_scaled=(x_train-mu_train)/sigma_train
x_val_scaled=(x_val-mu_train)/sigma_train
x_test_scaled=(x_test-mu_train)/sigma_train


def calculate_training_metrics(N, B, E):
    iteration_per_epoch=math.ceil(N/B)
    total_updates=iteration_per_epoch*E
    return iteration_per_epoch , total_updates
# Verification using task specs (N=14448, B=64, E=50)
I, U = calculate_training_metrics(N=14448, B=64, E=50)

print(f"Iterations per Epoch (I): {I}")  
print(f"Total Parameter Updates (U): {U}")  

# ==========================================
# Phase 2: Vectorized Linear Regression from Scratch
# ==========================================

class LinearRegressionNumPy:
    def __init__(self,lr=0.01,epochs=1000):
        self.lr=lr
        self.epochs=epochs
        self.w=None
        self.b=None
        self.loss_history=[]
    def compute_cost(self,x,y):
        m=x.shape[0]
        y_hat=np.dot(x,self.w)+self.b
        cost=(1/(2*m))*np.sum((y_hat-y)**2)
        return cost
    def fit_gradient_descent(self,x,y):
        m,n=x.shape
        self.w=np.zeros((n,1))
        self.b=0.0
        start_time=time.time()
        for epoch in range(self.epochs):
            y_hat=np.dot(x,self.w)+self.b
            error=y_hat-y
            # Vectorized Analytical Gradients
            dw=(1/m)*np.dot(x.T,error)
            db=(1/m)*np.sum(error)
            
            # Parameter Updates
            self.w-=self.lr*dw
            self.b-=self.lr*db
            # record cost
            cost=self.compute_cost(x,y)
            self.loss_history.append(cost)
            
        execution_time = time.time() - start_time
        return execution_time
    def fit_normal_equation(self, X, y):
        start_time = time.time()
        m = X.shape[0]
        
        # Augment X with a column of ones for bias
        X_aug = np.hstack([np.ones((m, 1)), X])
        
        # Closed-form solution: theta = (X_aug^T * X_aug)^(-1) * X_aug^T * y
        theta = np.linalg.inv(X_aug.T @ X_aug) @ X_aug.T @ y
        
        execution_time = time.time() - start_time
        
        b_normal = theta[0, 0]
        w_normal = theta[1:]
        
        return w_normal, b_normal, execution_time

# Run & Compare Both Methods
model_gd = LinearRegressionNumPy(lr=0.01, epochs=1000)
time_gd = model_gd.fit_gradient_descent(x_train_scaled, y_train)

model_ne = LinearRegressionNumPy()
w_ne, b_ne, time_ne = model_ne.fit_normal_equation(x_train_scaled, y_train)

print(f"Gradient Descent Execution Time: {time_gd:.5f} seconds")
print(f"Normal Equation Execution Time:  {time_ne:.5f} seconds")
print(f"GD Final Loss: {model_gd.loss_history[-1]:.4f}")


#Phase 3: Advanced Optimization Engines (Momentum & Adam)

class SGDMomentumOptimizer:
    def __init__(self,lr=0.01,beta=0.9):
        self.beta=beta
        self.lr=lr
        self.v_w=None
        self.v_b=None
    def update(self,w,b,dw,db):
        if self.v_w is None:
            self.v_w=np.zeros_like(w)
            self.v_b=0
# 1. Calculate Velocity Accumulation: v_t = beta * v_{t-1} + (1 - beta) * gradient
        self.v_w = self.beta * self.v_w + (1 - self.beta) * dw
        self.v_b = self.beta * self.v_b + (1 - self.beta) * db
    # 2. Update Parameters: w_{t+1} = w_t - alpha * v_t
        w_updated = w - self.lr * self.v_w
        b_updated = b - self.lr * self.v_b
        return w_updated, b_updated
class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        
        # 1st & 2nd Moments for weights and bias
        self.m_w, self.v_w = None, None
        self.m_b, self.v_b = None, None
        
        # Time step counter for bias correction
        self.t = 0
    def update(self, w, b, dw, db):
        self.t += 1  # Increment step counter
        
        # Initialize moment matrices on first iteration
        if self.m_w is None:
            self.m_w = np.zeros_like(w)
            self.v_w = np.zeros_like(w)
            self.m_b = 0.0
            self.v_b = 0.0

        # 1. Update 1st moment vector (Mean of gradients)
        self.m_w = self.beta1 * self.m_w + (1 - self.beta1) * dw
        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * db

        # 2. Update 2nd moment vector (Uncentered variance of gradients)
        self.v_w = self.beta2 * self.v_w + (1 - self.beta2) * (dw ** 2)
        self.v_b = self.beta2 * self.v_b + (1 - self.beta2) * (db ** 2)

        # 3. Compute bias-corrected 1st moment
        m_w_hat = self.m_w / (1 - (self.beta1 ** self.t))
        m_b_hat = self.m_b / (1 - (self.beta1 ** self.t))

        # 4. Compute bias-corrected 2nd moment
        v_w_hat = self.v_w / (1 - (self.beta2 ** self.t))
        v_b_hat = self.v_b / (1 - (self.beta2 ** self.t))

        # 5. Update Parameters
        w_updated = w - self.lr * (m_w_hat / (np.sqrt(v_w_hat) + self.eps))
        b_updated = b - self.lr * (m_b_hat / (np.sqrt(v_b_hat) + self.eps))

        return w_updated, b_updated
def train_with_optimizer(X_train, y_train, X_val, y_val, optimizer, epochs=100):
    m, n = X_train.shape
    w = np.zeros((n, 1))
    b = 0.0
    val_loss_history = []

    for epoch in range(epochs):
        # Forward pass on Train
        y_hat_train = np.dot(X_train, w) + b
        error_train = y_hat_train - y_train
        
        # Calculate Gradients
        dw = (1 / m) * np.dot(X_train.T, error_train)
        db = (1 / m) * np.sum(error_train)
        
        # Update parameters via Optimizer
        if optimizer is None: # Plain SGD
            w -= 0.01 * dw
            b -= 0.01 * db
        else:
            w, b = optimizer.update(w, b, dw, db)
            
        # Compute Validation Loss (Mean Squared Error)
        y_hat_val = np.dot(X_val, w) + b
        val_loss = (1 / (2 * X_val.shape[0])) * np.sum((y_hat_val - y_val) ** 2)
        val_loss_history.append(val_loss)
        
    return val_loss_history

# 2. Run Experiments for 100 Epochs
epochs = 100
sgd_val_loss = train_with_optimizer(x_train_scaled, y_train, x_val_scaled, y_val, optimizer=None, epochs=epochs)
momentum_val_loss = train_with_optimizer(x_train_scaled, y_train, x_val_scaled, y_val, optimizer=SGDMomentumOptimizer(lr=0.01, beta=0.9), epochs=epochs)
adam_val_loss = train_with_optimizer(x_train_scaled, y_train, x_val_scaled, y_val, optimizer=AdamOptimizer(lr=0.05), epochs=epochs)

# 3. Plot Loss Trajectories
plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs + 1), sgd_val_loss, label='Plain SGD', color='red', linestyle='--')
plt.plot(range(1, epochs + 1), momentum_val_loss, label='SGD + Momentum', color='blue')
plt.plot(range(1, epochs + 1), adam_val_loss, label='Adam', color='green', linewidth=2)

plt.title('Validation Loss Trajectory Comparison')
plt.xlabel('Epochs')
plt.ylabel('Validation MSE Loss')
plt.legend()
plt.grid(True)
plt.show()


class LogisticRegressionNumPy:
    def __init__(self,lr=0.01,epochs=1000,l2_lambda=0.1):
        self.lr=lr
        self.epochs=epochs
        self.l2_lambda=l2_lambda
        self.w=None
        self.b=None
        self.loss_history=[]
    def sigmoid(self,z):
        z_clipped=np.clip(z,-250,250)
        return 1 / (1+np.exp(-z_clipped))
    def compute_loss(self,x,y):
        m=x.shape[0]
        z=np.dot(x,self.w)+self.b
        y_hat=self.sigmoid(z)
        eps=10**-15
        y_hat=np.clip(y_hat,eps,1-eps)
        bce_loss=((-1/m)*np.sum((y*np.log(y_hat)+(1-y)*(np.log(1-y_hat)))))
        l2_penalty=(self.l2_lambda/(2*m))*np.sum(self.w**2)
        return bce_loss+l2_penalty
    def fit(self,x,y):
        m,n=x.shape 
        self.w=np.zeros((n,1))
        self.b=0
        for epoch in range(self.epochs):
            z=np.dot(x,self.w)+self.b
            y_hat=self.sigmoid(z)
            error=y_hat-y
            dw=((1/m)*((x.T@error)))+((self.l2_lambda/m)*self.w)
            db=(1/m)*np.sum(error)
            self.w=self.w-self.lr*dw
            self.b=self.b-self.lr*db
            loss=self.compute_loss(x,y)
            self.loss_history.append(loss)
    def predict_proba(self,x):
        z=np.dot(x,self.w)+self.b
        return self.sigmoid(z)
    def predict(self,x,threshold=0.5):
        return (self.predict_proba(x) >= threshold).astype(int)
            
            
x_moons , y_moons=make_moons(n_samples=300,noise=0.2,random_state=42)
y_moons=y_moons.reshape(-1,1)
def map_feature(x1,x2,degree=3):
    out=[]
    for i in range(1,degree+1):
        for j in range(i+1):
            out.append((x1**(i-j))*(x2**j))
    return np.hstack(out)
x_poly=map_feature(x_moons[:,0:1],x_moons[:,1:2],degree=3)
model_linear=LogisticRegressionNumPy(lr=0.1,epochs=2000,l2_lambda=0.01)
model_linear.fit(x_moons,y_moons)
model_poly=LogisticRegressionNumPy(lr=0.1,epochs=2000,l2_lambda=0.01)
model_poly.fit(x_poly,y_moons)
def plot_decision_boundary(model, x,y ,degree=1,title="decision_boundary"):
    x_min, x_max = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
    y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                        np.linspace(y_min, y_max, 200))
    
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    if degree > 1:
        mesh_points = map_feature(mesh_points[:, 0:1], mesh_points[:, 1:2], degree=degree)
        
    Z = model.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Spectral)
    plt.scatter(x[:, 0], x[:, 1], c=y.ravel(), cmap=plt.cm.Spectral, edgecolors='k')
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')

# Plot Both Boundaries Side-by-Side
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plot_decision_boundary(model_linear, x_moons, y_moons, degree=1, title="Linear Decision Boundary (Failed)")

plt.subplot(1, 2, 2)
plot_decision_boundary(model_poly, x_moons, y_moons, degree=3, title="Polynomial Decision Boundary (Degree 3)")

plt.tight_layout()
plt.show()
class KNNNumPy:
    def __init__(self,k,task_type="classification"):
        self.k=k 
        self.task_type=task_type
        self.x_train=None
        self.y_train=None
    def fit(self,x,y):
        self.x_train=x
        self.y_train=y
    def compute_distances_vectorized(self,x_test):
        square_x_test_sum=np.sum(x_test**2,axis=1,keepdims=True)
        square_x_train_sum=np.sum(self.x_train**2,axis=1,keepdims=True).T
        cross_term=np.dot(x_test,self.x_train.T)
        dist_sq=(square_x_test_sum)+(square_x_train_sum)-2*cross_term
        dist=np.sqrt(np.maximum(dist_sq,0.0))
        return dist
    def predict (self,x_test):
        dist=self.compute_distances_vectorized(x_test)
        knn_indices=np.argsort(dist,axis=1)[:,:self.k]
        predictions=[]
        for i in range(x_test.shape[0]):
            knn_labels=self.y_train[knn_indices[i]].ravel()
            if self.task_type=="classification":
                counts=np.bincount(knn_labels.astype(int))
                pred=np.argmax(counts)
            elif self.task_type == 'regression':
                pred = np.mean(knn_labels)
            predictions.append(pred)
        return np.array(predictions).reshape(-1, 1)
def plot_knn_boundaries(X, y, k_values=[1, 5, 15]):
    plt.figure(figsize=(18, 5))

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 150),
        np.linspace(y_min, y_max, 150)
    )

    mesh_points = np.c_[xx.ravel(), yy.ravel()]

    for idx, k in enumerate(k_values, 1):
        model = KNNNumPy(k=k, task_type="classification")
        model.fit(X, y)

        Z = model.predict(mesh_points)
        Z = Z.reshape(xx.shape)

        plt.subplot(1, len(k_values), idx)
        plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Spectral)
        plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap=plt.cm.Spectral, edgecolors="k")
        plt.title(f"K-NN Decision Boundary (K = {k})")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")

    plt.tight_layout()
    plt.show()

# Run Phase 5 Visualization
plot_knn_boundaries(x_moons, y_moons, k_values=[1, 5, 15])
# ==========================================
# Phase 6: Sparse Regularization Dynamics (L1 vs L2)
# ==========================================

class RegularizedLinearRegressionNumPy:
    def __init__(self, lr=0.01, epochs=1000, penalty='l2', l1_lambda=0.1, l2_lambda=0.1):
        self.lr = lr
        self.epochs = epochs
        self.penalty = penalty
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        self.w = None
        self.b = None

    def fit(self, x, y):
        m, n = x.shape
        self.w = np.zeros((n, 1))
        self.b = 0.0
        
        for epoch in range(self.epochs):
            y_hat = np.dot(x, self.w) + self.b
            error = y_hat - y
            
            dw = (1 / m) * np.dot(x.T, error)
            db = (1 / m) * np.sum(error)
            
            if self.penalty == 'l2':
                dw += (self.l2_lambda / m) * self.w
            elif self.penalty == 'l1':
                dw += (self.l1_lambda / m) * np.sign(self.w)
            elif self.penalty == 'elasticnet':
                dw += (self.l1_lambda / m) * np.sign(self.w) + (self.l2_lambda / m) * self.w
            
            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, x):
        return np.dot(x, self.w) + self.b

np.random.seed(42)
n_samples, n_features = 200, 50

x_sparse = np.random.randn(n_samples, n_features)
true_w = np.zeros((n_features, 1))
true_w[:5] = np.array([[3.0], [-2.0], [4.5], [-1.5], [2.5]])
y_sparse = np.dot(x_sparse, true_w) + np.random.randn(n_samples, 1) * 0.5

model_l1 = RegularizedLinearRegressionNumPy(lr=0.05, epochs=2000, penalty='l1', l1_lambda=2.0)
model_l1.fit(x_sparse, y_sparse)

model_l2 = RegularizedLinearRegressionNumPy(lr=0.05, epochs=2000, penalty='l2', l2_lambda=2.0)
model_l2.fit(x_sparse, y_sparse)

plt.figure(figsize=(12, 5))
plt.plot(model_l1.w, 'ro-', label='L1 Regularization')
plt.plot(model_l2.w, 'bs--', label='L2 Regularization')
plt.axhline(0, color='gray', linestyle=':')
plt.title('L1 vs L2 Weight Profiles')
plt.xlabel('Feature Index')
plt.ylabel('Weight Value')
plt.legend()
plt.grid(True)
plt.show()


# ==========================================
# Phase 7: Model Evaluation Metrics
# ==========================================

class RegressionEvaluator:
    @staticmethod
    def mse(y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)
    
    @staticmethod
    def rmse(y_true, y_pred):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    @staticmethod
    def mae(y_true, y_pred):
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def r2_score(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot)


class ClassificationEvaluator:
    @staticmethod
    def confusion_matrix(y_true, y_pred):
        y_true = y_true.ravel()
        y_pred = y_pred.ravel()
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        return np.array([[tn, fp], [fn, tp]])
    
    @staticmethod
    def accuracy(y_true, y_pred):
        return np.mean(y_true.ravel() == y_pred.ravel())
    
    @staticmethod
    def precision(y_true, y_pred):
        cm = ClassificationEvaluator.confusion_matrix(y_true, y_pred)
        tp = cm[1, 1]
        fp = cm[0, 1]
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    @staticmethod
    def recall(y_true, y_pred):
        cm = ClassificationEvaluator.confusion_matrix(y_true, y_pred)
        tp = cm[1, 1]
        fn = cm[1, 0]
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    @staticmethod
    def f1_score(y_true, y_pred):
        p = ClassificationEvaluator.precision(y_true, y_pred)
        r = ClassificationEvaluator.recall(y_true, y_pred)
        return 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0


y_reg_pred = model_l2.predict(x_sparse)
print("Regression Evaluation:")
print(f"MSE:  {RegressionEvaluator.mse(y_sparse, y_reg_pred):.4f}")
print(f"RMSE: {RegressionEvaluator.rmse(y_sparse, y_reg_pred):.4f}")
print(f"MAE:  {RegressionEvaluator.mae(y_sparse, y_reg_pred):.4f}")
print(f"R2:   {RegressionEvaluator.r2_score(y_sparse, y_reg_pred):.4f}")

knn_eval = KNNNumPy(k=5, task_type='classification')
knn_eval.fit(x_train_scaled, y_train)
y_cls_pred = knn_eval.predict(x_val_scaled)

print("\nClassification Evaluation:")
print("Confusion Matrix:\n", ClassificationEvaluator.confusion_matrix(y_val, y_cls_pred))
print(f"Accuracy:  {ClassificationEvaluator.accuracy(y_val, y_cls_pred):.4f}")
print(f"Precision: {ClassificationEvaluator.precision(y_val, y_cls_pred):.4f}")
print(f"Recall:    {ClassificationEvaluator.recall(y_val, y_cls_pred):.4f}")
print(f"F1 Score:  {ClassificationEvaluator.f1_score(y_val, y_cls_pred):.4f}")