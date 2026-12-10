# Perceptron

<img width="631" height="190" alt="image" src="https://github.com/user-attachments/assets/3356bc7c-d312-4b5b-9bc2-467143e46597" />

```python
Perceptron is  like a little robot decision-maker that only knows to say "YES"(1) or 
"NO"(0) and in sklearn, Perceptron trains it fast using stochastic gradient descent 
with a hinge-style loss.
```

### Anology

You wanna play outside. You look at 2 clues. 

1. Is it sunny? (clue 1)
2. Are friends outside? (clue 2)

Not all clues matter same. Friends might be super important, while sunshine is a nice bonus. So we give each clue “**an importance score”(a weight).** 

```python
Sunshine = 2 points
Friends outside = 5 points
bias = -4
You also have a grumpy mood rule (the **bias**)—say, you need **at least 4 points** 
before you put your shoes on.

#### Formula
z = w1x1 + w2x2 + b 
```

Now robot brain adds up the points:

```python
### 1st example
If it is sunny(1) and friends outside(1) --> 2 + 5 = 7 - bias(-4) = 3

3 > 0, robot says ""YES! GO PLAY OUTSIDE""

### 2nd example
If it is sunny(1) and no friends are out(0) --> 2 + 0 - 4 = -2
-2 < 0, robot says "NO! STAY INSIDE"
```

**How does it learn?**If the robot says "No," you stay inside, and it turns out to be the best day ever, you tell the robot: *"Oops, you guessed wrong!"* Next time, the robot turns up the importance points for the clues that were right so it won't make the same mistake again.

### How <sklearn.linear_model.Perceptron> works under the hood?

1. **Same engine as `SGDClassifier`:** `Perceptron` is a specialized wrapper around scikit-learn's Stochastic Gradient Descent engine (`SGDClassifier(loss="perceptron", eta0=1.0, learning_rate="constant", penalty=None)`).
2. **Label encoding (`-1` and `+1`):** Internally, binary targets are mapped to `-1` and `+1` rather than `0` and `1`.
3. z = wx+b
    
    margin = z * y_true
    
    if margin > 0, ——> no need to change weights
    
    if margine ≤ 0 ——→ need to change weights
    

### Sklearn implementation

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split

# 1. Create simple binary data
X, y = make_classification(n_samples=200, n_features=2, n_redundant=0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Initialize and train the Perceptron
clf = Perceptron(max_iter=1000, eta0=0.1, random_state=42)
clf.fit(X_train, y_train)

# 3. Inspect learned weights, bias, and accuracy
print("Weights (coef_):", clf.coef_)
print("Bias (intercept_):", clf.intercept_)
print("Test Accuracy:", clf.score(X_test, y_test))

```

### Pure implementation with Math

```python
import numpy as np

class PurePerceptron:
    def __init__(self, lr=0.1, epochs=20):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None

    def step_function(self, z):
        return np.where(z >= 0, 1, 0)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for _ in range(self.epochs):
            errors = 0
            for xi, yi in zip(X, y):
                # 1. Forward pass
                z = np.dot(self.w, xi) + self.b
                y_hat = self.step_function(z)

                # 2. Compute error & update
                error = yi - y_hat
                if error != 0:
                    self.w += self.lr * error * xi
                    self.b += self.lr * error
                    errors += 1

            # Stop early if 0 mistakes in a full pass
            if errors == 0:
                break

    def predict(self, X):
        z = X @ self.w + self.b
        return self.step_function(z)

# Example: Logical AND gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])

model = PurePerceptron(lr=0.1, epochs=20)
model.fit(X, y)

print("Weights:", model.w)       # e.g., [0.2 0.1]
print("Bias:", model.b)          # e.g., -0.2
print("Predictions:", model.predict(X))  # [0 0 0 1]

```

Perceptron uses gradient descent to fix errors and it continues as the number of epochs. 

Epoch is complete walkthrough of the data and updating weights/bias and it has several iterations(steps).

Perceptron goes through the AND and OR gates with 100 % accuracy and it can set a line to separate 1 from 0. So it is linear. **z = w1x1 + w2x2 + b,** this is linear.

Perceptron is weak when data is non-linear in where **XOR** comes here.

### XOR (Exclusive OR)

It is a logical operation that returns `1` when the two inputs are **different**, and `0` when they are the same.

<img width="1834" height="1234" alt="image" src="https://github.com/user-attachments/assets/17950a85-f5ed-44af-a8f7-6d92c18ae084" />


A single straight line cannot separate the two classes correctly.

That’s why:

- Single-layer Perceptron → Cannot learn XOR.
- Multi-layer Perceptron (MLP) → Can learn XOR using hidden layers and nonlinear activation functions.

### MLP - Multi Layer Perceptron

MLP solves XOR using hidden layers with multiple neurons.

**<< Anology>>** 

An MLP (Multi-Layer Perceptron) solves XOR by **teaming up two simple guards instead of relying on just one.**

Imagine you are guarding a secret clubhouse, and the password rule (XOR) is: **"You can only come in if ONE friend brings snacks, NOT both, and NOT zero."**

**Why One Guard Fails**

A single perceptron is like **one guard** who can only draw **one straight chalk line** on the ground to separate the "Yes" kids from the "No" kids.

If both friends bring snacks (1, 1) -> **NO**

- If both friends bring snacks (1, 1) -> **NO**
- If neither brings snacks (0, 0) -> **NO**
- If only Friend A brings snacks (1, 0) ->YES
- If only Friend B brings snacks (0, 1) -> **YES**

Because the "Yes" kids are standing on opposite corners, one straight line can never group them together without trapping a "No" kid.

**How the MLP Team Solves It**

<img width="711" height="294" alt="image" src="https://github.com/user-attachments/assets/e4a77930-aa3e-4f6a-a893-4e559055b8a6" />


Instead of one guard, an MLP hires a **team of three guards** split into two layers:

**Step 1: The Hidden Layer (Two Scout Guards)**

You put two guards at the front door. Each guard only has to draw **one easy straight line**:

**Guard 1 (The "At Least One" Scout):** Checks if *at least one* friend brought snacks (this is just an **OR** gate).
    ◦ (0, 0) -> Says **NO (0)**
    ◦ (1, 0) -> Says **YES (1)**
    ◦ (0, 1) -> Says **YES (1)**
    ◦ (1, 1) -> Says **YES (1)**

**Guard 2 (The "Not Both" Scout):** Checks that they *didn't both* bring snacks (this is a **NAND** gate).
    ◦ (0, 0) -> Says **YES (1)**
    ◦ (1, 0) -> Says **YES (1)**
    ◦ (0, 1) -> Says **YES (1)**
    ◦ (1, 1) -> Says **NO (0)**

**Step 2: The Output Layer (The Boss Guard)**

Now, the Boss Guard at the inner door doesn't even look at the kids or the snacks. The Boss **only listens to what Guard 1 and Guard 2 say**, and uses a simple **AND** rule: *"I only open the door if BOTH scouts say YES."*

Look at what happens for every combo:

- **No snacks (0, 0):** Guard 1 says NO, Guard 2 says YES. -> Boss says **NO (0)**.
- **Only Friend A (1, 0):** Guard 1 says YES, Guard 2 says YES. -> Boss says **YES (1)**.
- **Only Friend B (0, 1):** Guard 1 says YES, Guard 2 says YES. -> Boss says **YES (1)**.
- **Both bring snacks (1, 1):** Guard 1 says YES, Guard 2 says NO. -> Boss says **NO (0)**.
