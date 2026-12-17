from torch import no_grad, stack
from torch.utils.data import DataLoader
from torch.nn import Module


"""
Functions you should use.
Please avoid importing any other torch functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch.nn import Parameter, Linear
from torch import optim, tensor, tensordot, empty, ones
from torch.nn.functional import cross_entropy, relu, mse_loss
from torch import movedim


class PerceptronModel(Module):
    def __init__(self, dimensions):
        """
        Initialize a new Perceptron instance.

        A perceptron classifies data points as either belonging to a particular
        class (+1) or not (-1). `dimensions` is the dimensionality of the data.
        For example, dimensions=2 would mean that the perceptron must classify
        2D points.

        In order for our autograder to detect your weight, initialize it as a 
        pytorch Parameter object as follows:

        Parameter(weight_vector)

        where weight_vector is a pytorch Tensor of dimension 'dimensions'

        
        Hint: You can use ones(dim) to create a tensor of dimension dim.
        """
        super(PerceptronModel, self).__init__()
        # initialize parameter weight vector
        init_weights = ones(1, dimensions)
        self.w = Parameter(init_weights)

    def get_weights(self):
        """
        Return a Parameter instance with the current weights of the perceptron.
        """
        return self.w

    def run(self, x):
        """
        Calculates the score assigned by the perceptron to a data point x.

        Inputs:
            x: a node with shape (1 x dimensions)
        Returns: a node containing a single number (the score)

        The pytorch function `tensordot` may be helpful here.
        """
        flat_w = self.w.reshape(-1)
        flat_x = x.reshape(-1)
        score_result = tensordot(flat_w, flat_x, dims=1)
        return score_result.unsqueeze(0)


    def get_prediction(self, x):
        """
        Calculates the predicted class for a single data point `x`.

        Returns: 1 or -1
        """
        score_val = self.run(x).item()
        if score_val >= 0:
            return 1
        else:
            return -1



    def train(self, dataset):
        """
        Train the perceptron until convergence.
        You can iterate through DataLoader in order to 
        retrieve all the batches you need to train on.

        Each sample in the dataloader is in the form {'x': features, 'label': label} where label
        is the item we need to predict based off of its features.
        """        
        with no_grad():
            dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
            found_error = True
            while found_error:
                found_error = False
                for batch in dataloader:
                    sample_x = batch['x']
                    true_label = batch['label']
                    prediction = self.get_prediction(sample_x)
                    if prediction != true_label:
                        found_error = True
                        self.w += sample_x * true_label



class RegressionModel(Module):
    """
    A neural network model for approximating a function that maps from real
    numbers to real numbers. The network should be sufficiently large to be able
    to approximate sin(x) on the interval [-2pi, 2pi] to reasonable precision.
    """
    def __init__(self):
        # Initialize your model parameters here
        super().__init__()
        
        in_sz = 1
        hid1 = 128
        hid2 = 64
        out_sz = 1
        
        self.layer1 = Linear(in_sz, hid1)
        self.layer2 = Linear(hid1, hid2)
        self.layer3 = Linear(hid2, out_sz)


    def forward(self, x):
        """
        Runs the model for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
        Returns:
            A node with shape (batch_size x 1) containing predicted y-values
        """
        first_hidden = self.layer1(x)
        first_activated = relu(first_hidden)
        second_hidden = self.layer2(first_activated)
        second_activated = relu(second_hidden)
        final_output = self.layer3(second_activated)
        return final_output

    
    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        Inputs:
            x: a node with shape (batch_size x 1)
            y: a node with shape (batch_size x 1), containing the true y-values
                to be used for training
        Returns: a tensor of size 1 containing the loss
        """
        predicted_output = self.forward(x)
        return mse_loss(predicted_output, y)
 
  

    def train(self, dataset):
        """
        Trains the model.

        In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
        batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

        Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
        is the item we need to predict based off of its features.

        Inputs:
            dataset: a PyTorch dataset object containing data to be trained on
            
        """
        lr = 0.001
        batch_size = 64
        max_epochs = 200
        target_loss = 0.02
        loader = DataLoader(dataset, batch_size=batch_size)
        opt = optim.Adam(self.parameters(), lr=lr)
        for epoch in range(max_epochs):
            loss_sum = 0
            batch_count = 0
            for data_batch in loader:
                x_batch = data_batch['x']
                y_batch = data_batch['label']
                opt.zero_grad()
                batch_loss = self.get_loss(x_batch, y_batch)
                batch_loss.backward()
                opt.step()
                loss_sum += batch_loss.item()
                batch_count += 1
            avg_epoch_loss = loss_sum / batch_count
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}, Loss: {avg_epoch_loss:.6f}")
            if avg_epoch_loss < target_loss:
                print(f"Target loss reached at epoch {epoch + 1}")
                break


            







class DigitClassificationModel(Module):
    """
    A model for handwritten digit classification using the MNIST dataset.

    Each handwritten digit is a 28x28 pixel grayscale image, which is flattened
    into a 784-dimensional vector for the purposes of this model. Each entry in
    the vector is a floating point number between 0 and 1.

    The goal is to sort each digit into one of 10 classes (number 0 through 9).

    (See RegressionModel for more information about the APIs of different
    methods here. We recommend that you implement the RegressionModel before
    working on this part of the project.)
    """
    def __init__(self):
        # Initialize your model parameters here
        super().__init__()
        in_sz = 28 * 28
        out_sz = 10
        
        # define multi-layer network for MNIST classification
        hid1 = 256
        hid2 = 128
        
        self.fc1 = Linear(in_sz, hid1)
        self.fc2 = Linear(hid1, hid2)
        self.fc3 = Linear(hid2, out_sz)



    def run(self, x):
        """
        Runs the model for a batch of examples.

        Your model should predict a node with shape (batch_size x 10),
        containing scores. Higher scores correspond to greater probability of
        the image belonging to a particular class.

        Inputs:
            x: a tensor with shape (batch_size x 784)
        Output:
            A node with shape (batch_size x 10) containing predicted scores
                (also called logits)
        """
        z1 = self.fc1(x)
        a1 = relu(z1)
        z2 = self.fc2(a1)
        a2 = relu(z2)
        return self.fc3(a2)


    def get_loss(self, x, y):
        """
        Computes the loss for a batch of examples.

        The correct labels `y` are represented as a tensor with shape
        (batch_size x 10). Each row is a one-hot vector encoding the correct
        digit class (0-9).

        Inputs:
            x: a node with shape (batch_size x 784)
            y: a node with shape (batch_size x 10)
        Returns: a loss tensor
        """
        return cross_entropy(self.run(x), y)

        

    def train(self, dataset):
        """
        Trains the model.
        """
        learn_rate = 0.001
        batch_sz = 128
        num_epochs_max = 50
        stop_threshold = 0.975
        batch_loader = DataLoader(dataset, batch_size=batch_sz)
        my_optimizer = optim.Adam(self.parameters(), lr=learn_rate)
        for ep in range(num_epochs_max):
            total_loss_epoch = 0
            count_batches = 0
            for cur_batch in batch_loader:
                cur_x = cur_batch['x']
                cur_y = cur_batch['label']
                my_optimizer.zero_grad()
                cur_loss = self.get_loss(cur_x, cur_y)
                cur_loss.backward()
                my_optimizer.step()
                total_loss_epoch += cur_loss.item()
                count_batches += 1
            avg_loss_epoch = total_loss_epoch / count_batches
            val_acc = dataset.get_validation_accuracy()
            print(f"Epoch {ep + 1}, Train Loss: {avg_loss_epoch:.6f}, Val Accuracy: {val_acc:.4f}")
            if val_acc >= stop_threshold:
                print(f"Reached validation accuracy of {val_acc:.4f}, stopping training")
                break
