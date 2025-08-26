import numpy as np


class Tensor:
    def __init__(self, data, children=(), requires_grad=False):
        self.data = np.array(data)
        self.grad = np.zeros_like(data)
        self.requires_grad = requires_grad
        self._pre = set(children)
        self._backward = lambda: None

    def __add__(self, other):
        assert isinstance(other, Tensor)
        out = Tensor(
            self.data + other.data,
            (self, other),
            (self.requires_grad or other.requires_grad),
        )

        def _backward():
            if self.requires_grad:
                self.grad += out.grad
            if other.requires_grad:
                other.grad += out.grad

        # funcation name ! not funcation's result
        out._backward = _backward
        return out

    def __matmul__(self, other):
        assert isinstance(other, Tensor)
        out = Tensor(
            self.data @ other.data,
            (self, other),
            (self.requires_grad or other.requires_grad),
        )

        def _backward():
            # shape
            if self.requires_grad:
                self.grad += out.grad @ other.data.T
            if other.requires_grad:
                other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        assert isinstance(other, Tensor)
        out = Tensor(
            self.data * other.data,
            (self, other),
            (self.requires_grad or other.requires_grad),
        )

        def _backward():
            if self.requires_grad:
                self.grad += (out.grad * other.data).reshape(other.grad.shape)
            if other.requires_grad:
                other.grad += (out.grad * self.data).reshape(other.grad.shape)

        out._backward = _backward
        return out

    def sum(self):
        out = Tensor(self.data.sum(), self, self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += np.ones_like(self.data) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        self.grad = np.ones_like(self.data)

        topo = []
        visited = set()

        def build_topo(node: Tensor):
            if node not in visited:
                visited.add(node)
                for child in node._pre:
                    build_topo(child)
                topo.append(node)

        build_topo(self)
        for node in reversed(topo):
            node._backward()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return Tensor(self.data[index])

    @property
    def shape(self):
        return self.data.shape


class F:
    @staticmethod
    def max(another: Tensor, other: Tensor):
        out = Tensor(
            np.maximum(another.data, other.data),
            (another, other),
            (another.requires_grad, other.requires_grad),
        )
        greater = (another.data >= other.data).astype(float)

        def _backward():
            if another.requires_grad:
                another.grad += out.grad * greater
            if other.requires_grad:
                other.grad += out.grad * np.abs(greater - 1.0)

        out._backward = _backward
        return out


class Module:
    def __init__(self):
        pass

    def forward(self, x):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        params = []
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, Module):
                params.extend(attr.parameters())
            elif isinstance(attr, Tensor) and attr.requires_grad:
                params.extend(attr)
        return params


class Linear(Module):
    def __init__(self, input_size: int, out_size: int, bias=True):
        super().__init__()
        self.weight = Tensor(np.zeros((input_size, out_size)), requires_grad=True)
        self.bias = Tensor(np.zeros(1), requires_grad=True) if bias else None
        self._xaiver_weight_init()

    def forward(self, inps: Tensor):
        out = inps @ self.weight
        if self.bias:
            out = out + self.bias
        return out

    def _xaiver_weight_init(self):
        input_size, out_size = self.weight.shape
        self.weight.data = np.random.rand(input_size, out_size) * np.sqrt(
            2 / (input_size + out_size)
        )


class SGD:
    def __init__(self, params: list[Tensor], lr: float):
        self.params = params
        self.lr = lr

    def step(self):
        for param in self.params:
            if param.requires_grad:
                param.data -= self.lr * param.grad

    def zero_grad(self):
        for param in self.params:
            param.grad = np.zeros_like(param.grad)


class Loss:
    @staticmethod
    def MSELoss(predict: Tensor, label: Tensor):
        out = predict + (Tensor(-1) * label)
        out = out * out
        return out


class ReLU(Module):
    def forward(self, x: Tensor):
        out = F.max(x, Tensor(0))
        return out


class Dataset:
    def __init__(self, features: Tensor, labels: Tensor):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return (self.features[index], self.labels[index])


class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool):
        self.dataset = dataset
        self.indices = np.arange(len(dataset))
        self.batch_size = batch_size
        if shuffle:
            np.random.shuffle(self.indices)

    def __iter__(self):
        for i in range(0, len(self.indices), self.batch_size):
            ids = self.indices[i : i + self.batch_size]
            yield self.dataset[ids]

    def __len__(self):
        return len(self.dataset)


class MLP(Module):
    def __init__(self, input_size, hidden_size, out_size):
        self.dense1 = Linear(input_size, hidden_size)
        self.relu = ReLU()
        self.dense2 = Linear(hidden_size, out_size)

    def forward(self, x):
        return self.dense2(self.relu(self.dense1(x)))


def main():
    X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32))
    y = Tensor(np.array([[0], [1], [1], [0]], dtype=np.int64))
    train_dataset = Dataset(X, y)
    train_data_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    loss_fn = Loss.MSELoss
    model = MLP(input_size=2, hidden_size=3, out_size=1)
    optimizer = SGD(model.parameters(), lr=0.01)
    for epoch in range(50):
        total_loss = Tensor(0)
        for inps, outs in train_data_loader:
            optimizer.zero_grad()
            predict = model(inps)
            loss = loss_fn(predict, outs)
            loss.backward()
            optimizer.step()
            total_loss += loss
        print(f"epoch : {epoch}, current loss : {total_loss.data.item()}")


if __name__ == "__main__":
    main()
    # a = Tensor([[1, 2]], requires_grad=True)
    # b = Tensor([[2], [3]], requires_grad=True)
    # c = Tensor(10, requires_grad=True)
    # ans = (a @ b) * c
    # ans.backward()
    # print(f"Tensor end, {a.grad}, {b.grad}, {c.grad}")
