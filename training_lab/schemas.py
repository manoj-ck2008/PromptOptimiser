"""Write the public example and local quarantine JSON Schema, draft 2020-12."""
from contract import ACTIONS, ROLES, STATES, ROOT, pretty, require

def obj(**fields):
    return dict(type="object",properties=fields,required=list(fields),additionalProperties=False)
def array(item):
    return dict(type="array",items=item)
def ref(name):
    return {"$ref":"#/$defs/"+name}
def enum(names):
    return {"enum":list(names)}
S=dict(type="string",minLength=1)
DIGEST=dict(type="string",pattern="^[a-f0-9]{64}$")
ID=dict(type="string",pattern="^[a-f0-9]{16}$")
V={"const":"2.1"}
def schema():
    defs={
        "turn":obj(role=enum(ROLES),text=S),
        "file":obj(name=S,state=enum(STATES)),
        "input":obj(message=S,history=array(ref("turn")),attachments=array(ref("file"))),
        "response":obj(action=enum(ACTIONS),text=S),
        "support":obj(claim=S,evidence=S,resolved=dict(type="boolean")),
        "example":obj(id=dict(type="string",pattern="^[a-f0-9]{20}$"),family=ID,
            split=enum(["train","dev","test","challenge"]),origin={"const":"synthetic"},kind=S,
            quad={"type":["string","null"]},x=ref("input"),y=ref("response"),keep=array(S),avoid=array(S)),
        "review":obj(schema_version=V,id=S,pack=enum(["private","arc7","agent7","gem1"]),
            source_sha256=DIGEST,family=ID,priority=enum([0,1,2]),
            blind=obj(message=S,evidence=array(obj(role=S,text={"type":"string"})),material={"type":"object"}),
            support=array(ref("support")),split={"const":"quarantine"},training_eligible={"const":False},
            offline_only=obj(original={"type":"object"},proposed={"type":["object","null"]},
                             provenance={"type":["object","null"]},events=array({"type":"object"})))}
    defs["response"]["allOf"]=[{"if":{"properties":{"action":{"const":"ask"}}},
                                "then":{"properties":{"text":{"pattern":"^[^?]+[?]$"}}}}]
    return {"$schema":"https://json-schema.org/draft/2020-12/schema",
            "title":"PromptOptimiser 2.1","$defs":defs,"oneOf":[ref("example"),ref("review")]}

def validate_record(row,doc=None):
    # Offline subset for these two envelopes. The notebook also runs a Draft202012Validator if available.
    import re
    from contract import check_response
    doc=doc or schema()
    def walk(v,s):
        if "$ref" in s:
            return walk(v,doc["$defs"][s["$ref"].split("/")[-1]])
        if "enum" in s:
            require(any(type(v)==type(k) and v==k for k in s["enum"]),"enum violation")
        if "const" in s:
            require(type(v)==type(s["const"]) and v==s["const"],"const violation")
        if "type" in s:
            types={"string":str,"integer":int,"object":dict,"array":list,"null":type(None),"boolean":bool}
            allowed=s["type"] if isinstance(s["type"],list) else [s["type"]]
            require(type(v) in [types[k] for k in allowed],"type violation")
        if "properties" in s:
            require(set(v)==set(s["required"]),"projection field mismatch")
            for k,f in s["properties"].items():
                walk(v[k],f)
        if "items" in s:
            for w in v:
                walk(w,s["items"])
        if "pattern" in s:
            require(re.fullmatch(s["pattern"],v),"invalid pattern")
        if "minLength" in s:
            require(len(v)>=s["minLength"],"empty field")
    which="review" if "offline_only" in row else "example"
    walk(row,doc["$defs"][which])
    if which=="example":
        check_response(row["y"])

if __name__=="__main__":
    (ROOT/"record.schema.json").write_bytes(pretty(schema()).encode())
