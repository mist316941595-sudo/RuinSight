import re


def canonical(command,request):
    words=command.split()
    if words[0]=="move" and request.get("active"):
        moves=request["active"][0]["moves"]
        token=words[1]
        i=int(token) if token.isdigit() else next((j+1 for j,m in enumerate(moves) if m["id"]==token),None)
        if i is None:return None
        return f"move {i}"+(" terastallize" if "terastallize" in words else "")
    if words[0]=="switch":
        key=lambda s:re.sub("[^a-z0-9]","",s.lower())
        name=key(" ".join(words[1:]))
        for j,p in enumerate(request["side"]["pokemon"]):
            if name in (str(j+1),key(p["ident"].split(": ",1)[-1]),key(p["details"].split(",")[0])):
                return f"switch {j+1}"
    return None
