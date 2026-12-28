text_lenght = len(response)
chuck_size = 500
overlap = 100
for i in range(0,text_lenght, chuck_size):
    chuck = text[i]