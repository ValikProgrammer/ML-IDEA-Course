import torch

class SimpleFCNN(torch.nn.Module):
    def __init__(
            self,
            channels=None,
            n_classes=10,
            activation=torch.nn.ReLU):
        super().__init__()
        channels = list(channels) if channels else [28 * 28]

        # Hidden layers: Linear + activation for every pair of neighbour widths.
        # channels=[784] gives an empty backbone (multiclass logistic regression).
        layers = []
        for in_features, out_features in zip(channels[:-1], channels[1:]):
            layers.append(torch.nn.Linear(in_features, out_features))
            layers.append(activation())
        self.backbone = torch.nn.Sequential(*layers)

        # Last layer: raw logits, no activation.
        self.classifier = torch.nn.Linear(channels[-1], n_classes)


    def __forward_kernel(self, signal):
        # [batch, 28, 28] -> [batch, 784]
        signal = signal.reshape([signal.shape[0], -1])
        signal = self.backbone(signal)
        signal = self.classifier(signal)
        return signal

    def forward(self, batch):
        signal = batch['data']['image']
        signal = self.__forward_kernel(signal)

        # Put the result into the batch
        batch['signals'] = {'output': signal}

        # Perform postprocessing after we get the output
        self.postprocessing(batch)

        return batch

    def postprocessing(self, batch):

        # Take network's output from the batch
        signal = batch['signals']['output']

        # The predicted class is the index of the largest logit.
        signal = signal.argmax(dim=1)

        # Put the processed result into the batch
        batch['postprocessed'] = {'class': signal}
