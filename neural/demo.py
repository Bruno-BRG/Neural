"""Demonstração: treina uma rede em dígitos escritos à mão, com a interface aberta.

    python -m neural.demo --model resnet
    python -m neural.demo --framework keras --model resnet
"""

from importlib import import_module

from neural.demo_data import arguments

if __name__ == "__main__":
    args = arguments()
    import_module(f"neural.demo_{args.framework}").main(args)
