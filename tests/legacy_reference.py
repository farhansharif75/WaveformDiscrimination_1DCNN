"""Verbatim copy of the original notebook's L_out / layer_L_out / WF1D_CNN, kept ONLY so the
regression tests can check that the refactored model is numerically identical.
Do not import this from library code."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

def L_out(L_in, kernel_size, stride=1, padding=0, dilation=1):
    """
    For a given layer with specified parameters, calculates the shape of the
    output tensor from the shape of the input to that layer.

    Parameters:
    L_in (int): The input length of the tensor.
    kernel_size (int): The size of the kernel (filter).
    stride (int): The stride of the convolution/pooling operation. Default is 1.
    padding (int): The padding applied to the input. Default is 0.
    dilation (int): The dilation factor of the kernel. Default is 1.

    Returns:
    int: The output length of the tensor.
    """
    if L_in <= 0 or kernel_size <= 0 or stride <= 0 or dilation <= 0:
        raise ValueError("L_in, kernel_size, stride, and dilation must be positive integers.")
    if kernel_size > L_in + 2 * padding:
        raise ValueError(f"Kernel size {kernel_size} is too large for input length {L_in} with padding {padding}.")
    
    return (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

def layer_L_out(current_length, layer_config):
    """
    Compute the length of the output tensor for a specified layer configuration.

    Parameters:
    - current_length (int): The length of the input tensor.
    - layer_config (dict): A dictionary specifying layer parameters.
      - For 'conv': {'type': 'conv', 'kernel_size': int, 'stride': int (optional), 'padding': int (optional)}
      - For 'pool': {'type': 'pool', 'kernel_size': int, 'stride': int (optional), 'padding': int (optional)}

    Returns:
    - int: The length of the output tensor after applying the layer.

    Raises:
    - ValueError: If `layer_config['type']` is not 'conv' or 'pool', or if required parameters are missing.
    """
    # Validate layer type
    layer_type = layer_config.get('type')
    if layer_type not in {'conv', 'pool'}:
        raise ValueError(f"Invalid layer type: '{layer_type}'. Expected 'conv' or 'pool'.")

    # Extract parameters with defaults
    kernel_size = layer_config.get('kernel_size')
    # kernel_size needs specification
    if kernel_size is None:
        raise ValueError("Layer configuration must include 'kernel_size'.")

    # Others don't
    stride = layer_config.get('stride', 1 if layer_type == 'conv' else kernel_size) # In line with PyTorch doc, have different defaults
    padding = layer_config.get('padding', 0)

    # Calculate output length
    return L_out(current_length, kernel_size=kernel_size, stride=stride, padding=padding)

class WF1D_CNN(nn.Module):
    def __init__(self, input_length, layers_config, fc_layers_config, 
                 activation_fn = nn.ReLU, dropout_prob = 0.5, batch_norm = False):
        """
        Dynamically build a 1D CNN with arbitrary configurations of convolutional, 
        pooling, and fully connected layers, with (optional) specification of 
        activation functions for each layer and (optional) inclusion of Dropout for fully-connected layers and 
        BatchNormalization for convolutional layers.

        Designed for binary classification, uses a sigmoid activation for the final
        output layer.
        
        Parameters:
        - input_length (int): Length of the input tensor.
        
        - layers_config (list of dicts): Each dict specifies the parameters for a Conv1D or MaxPool1D layer:
          - {'type': 'conv', 'in_channels': int, 'out_channels': int, 'kernel_size': int,
             'stride': int, 'padding': int, 'act_fc:' callable activation function}
             
          - {'type': 'pool', 'kernel_size': int, 'stride': int, 'padding': int}
          
        - fc_layers_config (list of dicts): Each dict specifies the parameters for a fully connected layer:
          - {'in_features': int, 'out_features': int, 'act_fn:' callable activation function}
          
        - activation_fn (nn.Module): Activation function to use. Default is nn.ReLU.
        
        - dropout_prob (float): Dropout probability for fully connected layers. Default is 0.5.
        
        - batch_norm (bool): Whether to include BatchNorm1d after convolutional layers. Default is False.
        """
        
        super(WF1D_CNN, self).__init__()

        # Validate configurations
        if not isinstance(layers_config, list) or not all(isinstance(cfg, dict) for cfg in layers_config):
            raise ValueError("layers_config must be a list of dictionaries.")
        
        if not isinstance(fc_layers_config, list) or not all(isinstance(cfg, dict) for cfg in fc_layers_config):
            raise ValueError("fc_layers_config must be a list of dictionaries.")
        
        if not callable(activation_fn):
            raise ValueError("activation_fn must be a callable (activation function).")
        
        # Store layers
        self.cp_layers = nn.ModuleList() # Convolutional and pooling layers
        self.fc_layers = nn.ModuleList() # Fully connected layers

        # Track current tensor length
        current_length = input_length
        
        # Need to track output lengths from conv. layers
        # To feed to 1st fully-connected layer
        last_out_channels = None 

        # Keep track of the last convolutional layer, used later
        last_conv_layer = None
        last_conv_index = 0
        
        # Add convolutional and pooling layers
        for i, layer_config in enumerate(layers_config):
            layer_type = layer_config['type']

            # Some additional checks to ensure all required parameters for layer have been specified
            required_keys = ['type']
            if layer_type == 'conv':
                required_keys.extend(['in_channels', 'out_channels', 'kernel_size'])
            elif layer_type == 'pool':
                required_keys.extend(['kernel_size'])
            for key in required_keys:
                if key not in layer_config:
                    raise ValueError(f"Missing key '{key}' in layer configuration.")

            # Conv. layer, at least specify:'in_channels', 'out_channels', and 'kernel_size'
            # In line with PyTorch doc, where these have no default values
            if layer_type == 'conv':
                # Just to avoid errors in user-defined specifications in in/out channels of conv. layers
                if i == 0:
                    in_channels = layer_config['in_channels']
                else:
                    if layer_config['in_channels'] != last_conv_layer['out_channels']:
                        print(f"Mismatch in in/out channels between conv. layers at indices {last_conv_index} and {i}.\
                        \nExpected in_channels = {last_conv_layer['out_channels']}, but got in_channels = {layer_config['in_channels']}.\
                        \nProceeding with corrected in_channels = {last_conv_layer['out_channels']} based on the first layer's out_channels.")
                    
                    in_channels = last_conv_layer['out_channels']
                conv_layer = nn.Conv1d(
                        in_channels = in_channels,
                        out_channels = layer_config['out_channels'],
                        kernel_size = layer_config['kernel_size'],
                        stride = layer_config.get('stride', 1),
                        padding = layer_config.get('padding', 0)
                    )
                last_conv_layer = layer_config
                last_conv_index = i
                self.cp_layers.append(conv_layer)

                # BatchNorm after Conv1d, before activation function, if enabled
                if batch_norm:
                    self.cp_layers.append(nn.BatchNorm1d(layer_config['out_channels']))

                # Update length after conv.
                current_length = layer_L_out(current_length, layer_config)
                # Activation
                activation = layer_config.get('activation_fn', activation_fn)  # Use layer-specific or global default
                self.cp_layers.append(activation())

                # Update the last number of output channels. Only relevant in conv. layers.
                last_out_channels = layer_config['out_channels']

            # Pooling layer, at least specify 'kernel_size'
            # In line with PyTorch doc, where this has no default value
            elif layer_type == 'pool':
                pool_layer = nn.MaxPool1d(
                    kernel_size = layer_config['kernel_size'],
                    stride = layer_config.get('stride',  layer_config['kernel_size']), # default to kernel_size, as in PyTorch doc
                    padding = layer_config.get('padding', 0)
                )
                
                self.cp_layers.append(pool_layer)

                # Update length after pooling
                current_length = layer_L_out(current_length, layer_config)
                
            else:
                raise ValueError(f"Invalid layer type '{layer_type}' in layers_config. Expected 'conv' or 'pool'.")

        # Compute flattened size after all convolutional and pooling layers
        # Ensure last_out_channels is not None for cases with only pooling layers
        if last_out_channels is None:
            raise ValueError("No convolutional layers specified. Cannot compute flattened size.")
        
        flattened_size = current_length * last_out_channels

        # Add fully connected layers
        for i, fc_config in enumerate(fc_layers_config):
            # Fully connected layer, automatically handles user-defined mismatches, if any
            fc_layer = nn.Linear(
                in_features = flattened_size if i == 0 else fc_layers_config[i - 1]['out_features'],
                out_features = fc_config['out_features']
            )
            self.fc_layers.append(fc_layer)

            # Add activation for all layers and Dropout for regularization 
            # for all layers except the last. Set dropout_prob = 0 to disable Dropout.
            if i < len(fc_layers_config) - 1:
                activation = fc_config.get('activation_fn', activation_fn)
                self.fc_layers.append(activation())
                self.fc_layers.append(nn.Dropout(dropout_prob))

        # Add final output layer for binary classification (1 output, sigmoid activation)
        self.fc_layers.append(nn.Linear(fc_layers_config[-1]['out_features'], 1))
        self.fc_layers.append(nn.Sigmoid())  # Sigmoid activation for binary classification

    def set_loss_fn(self, loss_fn):
        """
        Set the loss function for the model.

        Parameters:
        - loss_fn (callable): A PyTorch loss function. We use nn.BCELoss for binary
         classification, since output layer already has a sigmoid activation function.
        """
        if not callable(loss_fn):
            raise ValueError("loss_fn must be a callable (loss function).")
            
        self.loss_fn = loss_fn
        
    def set_optimizer(self, optimizer, **kwargs):
        """
        Set the optimizer for the model.

        Parameters:
        - optimizer (torch.optim.Optimizer): Optimizer class (e.g., torch.optim.Adam, torch.optim.SGD).
        - kwargs: Additional keyword arguments for the optimizer (e.g., learning rate, weight decay).
        """

        if not issubclass(optimizer, torch.optim.Optimizer):
            raise ValueError("Optimizer must be a subclass of torch.optim.Optimizer.")

        if not list(self.parameters()):
            raise ValueError("Model parameters are not defined. Ensure the model is initialized properly.")

        self.optimizer = optimizer(self.parameters(), **kwargs)

    def forward(self, x, track_length=False, plot_feature_maps=False, ax = None):
        """
        Performs a forward pass through CNN.
    
        Parameters:
        - x (torch.Tensor): Input tensor to pass through model
        - track_length (bool): Optional tracking of tensor length through the network. For debugging.
        - plot_feature_maps (bool): If True, plots the feature maps after each convolutional layer.
        - ax (None): Axes for plotting feature maps. If None, new axes created. For aesthetics.
    
        Returns:
        - x (torch.Tensor): Final output tensor after passing through fully connected layers.
        """
        
        feature_maps = []  # List to store feature maps from convolutional layers
    
        # Pass through convolutional and pooling layers
        for layer in self.cp_layers:
            x = layer(x)
            if isinstance(layer, nn.Conv1d):  # Only store feature maps from convolutional layers
                feature_maps.append(x)
            
            if track_length and isinstance(layer, (nn.Conv1d, nn.MaxPool1d)):
                print(f"After {layer.__class__.__name__}: {x.shape}")
        
        # Optionally plot feature maps
        if plot_feature_maps:
            for i, feature_map in enumerate(feature_maps):
                feature_map = feature_map.squeeze(0)  # Remove batch dimension for plotting
                num_feature_maps = feature_map.shape[0]
                
                # Compute the absolute value of the feature map
                abs_feature_map = feature_map.abs()
                
                # Normalise each filter in the feature map
                normalized_feature_map = abs_feature_map.clone()
                for j in range(num_feature_maps):
                    min_val = normalized_feature_map[j].min()
                    max_val = normalized_feature_map[j].max()
                    normalized_feature_map[j] = (normalized_feature_map[j] - min_val) / (max_val - min_val + 1e-8)  # Add offset to avoid division by zero
                
                # Convert to numpy for plotting
                heatmap_data = normalized_feature_map.detach().cpu().numpy()  # (num_filters, sequence_length)

                fig, ax = plt.subplots(figsize=(12, 8))
                    
                # Create a 2D heatmap
                sns.heatmap(heatmap_data, cmap='inferno', ax=ax, cbar=True, xticklabels=100, yticklabels=True)
                
                ax.set_xlabel('Samples')
                ax.set_ylabel('Filter Number')
                ax.set_title(f"Absolute Normalized Feature Maps from Conv Layer {i + 1}")
            
                plt.tight_layout()
                plt.show()
    
        # Flatten the tensor
        x = x.view(x.size(0), -1)
    
        # Pass through fully connected layers
        for layer in self.fc_layers:
            x = layer(x)
            if track_length and isinstance(layer, nn.Linear):
                print(f"After {layer.__class__.__name__}: {x.shape}")
    
        # Ensure output shape is correct for binary classification
        assert x.shape[1] == 1, f"Output should have 1 feature, but got {x.shape[1]}."
    
        return x

    def train_step(self, x, y):
        """
        Perform a single training step: forward pass, loss computation, 
        backward pass, and optimizer step.
    
        Parameters:
        - x (torch.Tensor): Input data.
        - y (torch.Tensor): Ground truth labels.
    
        Returns:
        - float: Loss value for this step.
        """
        if self.loss_fn is None:
            raise ValueError("Loss function is not defined. Use `set_loss_fn()`.")
        if self.optimizer is None:
            raise ValueError("Optimizer is not defined. Use `set_optimizer()`.")
    
        # Zero the gradients
        self.optimizer.zero_grad()
    
        # Forward pass (these are 'soft' probabilites not 'hard' predictions)
        y_pred = self.forward(x)
    
        # Compute loss
        loss = self.loss_fn(y_pred, y)
    
        # Backward pass
        loss.backward()
    
        # Optimizer step
        self.optimizer.step()
        
        # Track gradients and weights
        grad_info = {}
        weight_info = {}
        for name, param in self.named_parameters():
            grad_info[name] = param.grad.mean().item()  # Track mean gradient for each parameter
            weight_info[name] = param.data.mean().item()  # Track mean weight for each parameter
    
        return loss.item(), grad_info, weight_info

    def train_epoch(self, dataloader, device='cpu', auc_track=True):
        """
        Train the model for one epoch, using self.train_step() method, for a given dataloader.
    
        Parameters:
        - dataloader (torch.utils.data.DataLoader): Dataloader providing batches of training data.
        - device (str): Device to run the model on ('cpu' or 'cuda'). (Optional)
        - auc_track (bool): Whether to track AUC-ROC score of predictions over training.
    
        Returns:
        - float: Average loss for the epoch.
        - float: Average accuracy (%) for the epoch.
        - float: AUC-ROC (%) for the epoch (if auc_track is True).
        """
        self.train()  # Set model to training mode
        total_loss = 0
        total_correct = 0
        total_samples = 0
        all_gradients = []  # To store gradients
        all_weights = []  # To store weights
    
        # Lists for AUC-ROC calculation
        y_true = []
        y_pred_probs = []
    
        for batch in dataloader:
            x, y = batch
            x, y = x.to(device), y.to(device)
    
            # Accumulate loss
            loss, grad_info, weight_info = self.train_step(x, y)
            total_loss += loss

            # Store gradients and weights for later visualization
            all_gradients.append(grad_info)
            all_weights.append(weight_info)
    
            # Forward pass
            y_pred = self.forward(x).detach().cpu().numpy()
            y_true.extend(y.cpu().numpy())
            y_pred_probs.extend(y_pred)
    
            # Binary predictions for accuracy
            y_pred_binary = (y_pred >= 0.5).astype(int)
            total_correct += (y_pred_binary.flatten() == y.cpu().numpy().flatten()).sum()
            total_samples += y.size(0)
    
        # Average loss for the epoch
        avg_loss = total_loss / len(dataloader)
    
        # Average accuracy for the epoch
        accuracy = (total_correct / total_samples)
    
        # AUC-ROC score (optional)
        if auc_track:
            y_true = np.array(y_true)
            # Check to ensure that true labels are not all 0s or 1s, 
            # so that AUC-ROC score can be calculated
            if len(np.unique(y_true)) == 1:
                print("Warning: AUC calculation is undefined for a dataset with only one class.")
                return None
            y_pred_probs = np.array(y_pred_probs).flatten()
            auc_score = roc_auc_score(y_true, y_pred_probs)
            return avg_loss, accuracy, auc_score, all_gradients, all_weights
    
        return avg_loss, accuracy, all_gradients, all_weights

    def evaluate_auc(self, dataloader, device = 'cpu', plot = True):
        """
        Calculate the AUC-ROC for the model on a given dataloader.

        Parameters:
        - dataloader (torch.utils.data.DataLoader): Dataloader providing batches of test data.
        - device (str): Device to run the model on ('cpu' or 'cuda'). (Optional)
        - plot (bool): Whether to plot the ROC curve. (Optional, default: True)

        Returns:
        - auc_score (float): AUC-ROC score for the test dataset.
        - fpr (array): False Positive Rate (FPR) for various thresholds.
        - tpr (array): True Positive Rate (TPR) for various thresholds.
        - thresholds (array): Thresholds used to calculate FPR and TPR.
        """
        self.eval()  # Set the model to evaluation mode
        y_true = []
        y_pred_probs = []

        with torch.no_grad():  # Disable gradient computation during evaluation
            for batch in dataloader:
                x, y = batch
                x, y = x.to(device), y.to(device)
                
                # Forward pass: Get model predictions (probabilities)
                y_pred = self.forward(x)

                # Collect true labels and predicted probabilities as arrays
                y_true.extend(y.cpu().numpy())
                y_pred_probs.extend(y_pred.cpu().numpy())

        # Convert lists to numpy arrays
        y_true = np.array(y_true)
        y_pred_probs = np.array(y_pred_probs).flatten()  # Flatten to 1D for AUC computation

        # Calculate AUC-ROC score (as a %-age)
        auc_score = roc_auc_score(y_true, y_pred_probs)

        # Calculations for ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)

        # Optionally, plot the ROC curve
        if plot:
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {auc_score:.4f})')
            plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Diagonal line
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('FPR')
            plt.ylabel('TPR')
            plt.title('ROC Curve')
            plt.legend(loc= 'best')
            plt.grid(True)
            plt.show()

        return auc_score, fpr, tpr, thresholds
