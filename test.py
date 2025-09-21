scores=[0.57725586, 0.35197202, 0.30810445, 0.18073345, 0.21507941]

index, score=sorted(list(enumerate(scores)) ,key=lambda x:x[1] )[-1]


print(index, score)