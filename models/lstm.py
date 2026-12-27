import torch.nn as nn


class LSTMClassifier(nn.Module):
    """Classify the final hidden state of a batch of feature sequences."""

    def __init__(self, input_size, hidden_size=16, output_size=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.fc(hidden[-1])
