import torch
import torch.optim as optim

from actor import Actor
from critic import AdaptiveCritic
from train import train


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actor = Actor(embed_dim=128, hidden_dim=128).to(device)
    critic = AdaptiveCritic(actor, hidden_dim=128, switch_epoch=20).to(device)

    opt_actor = optim.Adam(actor.parameters(), lr=1e-4)
    opt_critic = optim.Adam(critic.simple_net.parameters(), lr=1e-4)

    train(
        actor=actor,
        critic=critic,
        optimizer_actor=opt_actor,
        optimizer_critic=opt_critic,
        epochs=200,
        batch_size=256,
        n_customer=50,
        checkpoint_path="best_checkpoint.pt",
    )


if __name__ == "__main__":
    main()