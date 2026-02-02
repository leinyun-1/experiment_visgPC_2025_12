import json

def test_json():
    file_path = 'input/test.json'
    with open(file_path,'r') as f:
        text = json.load(f)
    print(text)
    print(len(text))

def exp_1():
    import inspect
    import sys
    try:
        from diffusers import DDIMScheduler
    except Exception as e:
        print('ERROR_IMPORT', e)
        sys.exit(0)
    import diffusers
    print('DIFFUSERS_PACKAGE:', diffusers.__file__)
    print('\n---DDIMScheduler SOURCE START---')
    print(inspect.getsource(DDIMScheduler))
    print('---DDIMScheduler SOURCE END---')

if __name__ == '__main__':
    #test_json()
    exp_1()