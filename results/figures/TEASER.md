# Teaser (pick one)

## Option A: one tweet  [image: tweets_v2/teaser_grid.png]

I built a simulator for training LLMs across "compute islands": GPU clusters joined by slow internet links.

Real training on one box, a simulated WAN in between, every run reproducible to the bit.

First surprise: DiLoCo "beat" DDP, until I tuned DDP's learning rate.

More soon.

## Option B: two tweets

1/  [image: tweets_v2/tweet1.png]
What happens when you train an LLM across GPU clusters that only talk over the internet?

I built islandsim to find out: real training on one 8×H100 box, a simulated WAN between the "islands", every run reproducible to the bit.

2/  [images: tweets_v2/tweet3.png, tweet4.png, tweet6.png, tweet8.png]
Early results at 150M:
• DiLoCo's "win" over DDP vanished once I tuned DDP's learning rate
• int4 compression: 7.8× fewer bytes, same loss
• one slow island leaves everyone blocked 45% of the time

Write-up soon.
