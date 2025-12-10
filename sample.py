# not more than 12 char
# must not contain spaces
# not contain digits
username = input("enter username")

if len(username) > 12:
    print("username is too long chutiye")
elif username.find(" ") :
    print("chutiye space kon deta hai")
elif username.is_digit():
    print("gandu number nai dalte usernameke andar")