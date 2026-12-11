// Reference: https://github.com/HorizenLabs/poseidon2/blob/main/plain_implementations/src/poseidon2/poseidon2_instance_bls12.rs (RC3, zkhash v0.2.0)
package poseidon2

import (
	"github.com/consensys/gnark/frontend"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/koalabear"
)

// Poseidon2 round constants for a state consisting of three BLS12-381 scalar field elements.
var rc3 [numExternalRounds + numInternalRounds][width]frontend.Variable

// Poseidon2 round constraints for a state consisting of 16 KoalaBear field elements.

var rc16 [28][KOALABEAR_WIDTH]koalabear.Variable

func init() {
	init_rc3()
	init_rc16()
}

func init_rc3() {
	round := 0

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x6f007a551156b3a449e44936b7c093644a0ed33f33eaccc628e942e836c1a875"),
		frontend.Variable("0x360d7470611e473d353f628f76d110f34e71162f31003b7057538c2596426303"),
		frontend.Variable("0x4b5fec3aa073df44019091f007a44ca996484965f7036dce3e9d0977edcdc0f6"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x67cf1868af6396c0b84cce715e539f849e06cd1c383ac5b06100c76bcc973a11"),
		frontend.Variable("0x555db4d1dced819f5d3de70fde83f1c7d3e8c98968e516a23a771a5c9c8257aa"),
		frontend.Variable("0x2bab94d7ae222d135dc3c6c5febfaa314908ac2f12ebe06fbdb74213bf63188b"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x66f44be5296682c4fa7882799d6dd049b6d7d2c950ccf98cf2e50d6d1ebb77c2"),
		frontend.Variable("0x150c93fef652fb1c2bf03e1a29aa871fef77e7d736766c5d0939d92753cc5dc8"),
		frontend.Variable("0x3270661e68928b3a955d55db56dc57c103cc0a60141e894e14259dce537782b2"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x073f116f04122e25a0b7afe4e2057299b407c370f2b5a1ccce9fb9ffc345afb3"),
		frontend.Variable("0x409fda22558cfe4d3dd8dce24f69e76f8c2aaeb1dd0f09d65e654c71f32aa23f"),
		frontend.Variable("0x2a32ec5c4ee5b1837affd09c1f53f5fd55c9cd2061ae93ca8ebad76fc71554d8"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x5848ebeb5923e92555b7124fffba5d6bd571c6f984195eb9cfd3a3e8eb55b1d4"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x270326ee039df19e651e2cfc740628ca634d24fc6e2559f22d8ccbe292efeead"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x27c6642ac633bc66dc100fe7fcfa54918af895bce012f182a068fc37c182e274"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x1bdfd8b01401c70ad27f57396989129d710e1fb6ab976a459ca18682e26d7ff9"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x491b9ba6983bcf9f05fe4794adb44a30879bf8289662e1f57d90f672414e8a4a"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x162a14c62f9a89b814b9d6a9c84dd678f4f6fb3f9054d373c832d824261a35ea"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2d193e0f76de586b2af6f79e3127feeaac0a1fc71e2cf0c0f79824667b5b6bec"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x46efd8a9a262d6d8fdc9ca5c04b0982f24ddcc6e9863885a6a732a3906a07b95"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x509717e0c200e3c92d8dca2973b3db45f0788294351ad07ae75cbb780693a798"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x7299b28464a8c94fb9d4df61380f39c0dca9c2c014118789e227252820f01bfc"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x044ca3cc4a85d73b81696ef1104e674f4feff82984990ff85d0bf58dc8a4aa94"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x1cbaf2b371dac6a81d0453416d3e235cb8d9e2d4f314f46f6198785f0cd6b9af"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x1d5b2777692c205b0e6c49d061b6b5f4293c4ab038fdbbdc343e07610f3fede5"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x56ae7c7a5293bdc23e85e1698c81c77f8ad88c4b33a5780437ad047c6edb59ba"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2e9bdbba3dd34bffaa30535bdd749a7e06a9adb0c1e6f962f60e971b8d73b04f"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2de11886b18011ca8bd5bae36969299fde40fbe26d047b05035a13661f22418b"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2e07de1780b8a70d0d5b4a3f1841dcd82ab9395c449be947bc998884ba96a721"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x0f69f1854d20ca0cbbdb63dbd52dad16250440a99d6b8af3825e4c2bb74925ca"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x5dc987318e6e59c1afb87b655dd58cc1d22e513a05838cd4585d04b135b957ca"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x48b725758571c9df6c01dc639a85f07297696b1bb678633a29dc91de95ef53f6"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x5e565e08c0821099256b56490eaee1d573afd10bb6d17d13ca4e5c611b2a3718"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2eb1b25417fe17670d135dc639fb09a46ce5113507f96de9816c059422dc705e"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x115cd0a0643cfb988c24cb44c3fab48aff36c661d26cc42db8b1bdf4953bd82c"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x26ca293f7b2c462d066d7378b999868bbb57ddf14e0f958ade801612311d04cd"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x4147400d8e1aaccf311a6b5b762011ab3e45326e4d4b9de26992816b99c528ac"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x6b0db7dccc4ba1b268f6bdcc4d372848d4a72976c268ea30519a2f73e6db4d55"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x17bf1b93c4c7e01a2a830aa162412cd90f160bf9f71e967ff5209d14b24820ca"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x4b431cd9efedbc94cf1eca6f9e9c1839d0e66a8bffa8c8464cac81a39d3cf8f1"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x35b41a7ac4f3c571a24f8456369c85dfe03c0354bd8cfd3805c86f2e7dc293c5"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x3b1480080523c439435927994849bea964e14d3beb2dddde72ac156af435d09e"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2cc6810031dc1b0d4950856dc907d57508e286442a2d3eb2271618d874b14c6d"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x6f4141c8401c5a395ba6790efd71c70c04afea06c3c92826bcabdd5cb5477d51"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x25bdbbeda1bde8c1059618e2afd2ef999e517aa93b78341d91f318c09f0cb566"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x392a4a8758e06ee8b95f33c25dde8ac02a5ed0a27b61926cc6313487073f7f7b"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x272a55878a08442b9aa6111f4de009485e6a6fd15db89365e7bbcef02eb5866c"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x631ec1d6d28dd9e824ee89a30730aef7ab463acfc9d184b355aa05fd6938eab5"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x4eb6fda10fd0fbde02c7449bfbddc35bcd8225e7e5c3833a0818a100409dc6f2"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2d5b308b0cf02cdfefa13c4e60e26239a6ebba011694dd129b925b3c5b21e0e2"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x16549fc6af2f3b72dd5d293d72e2e5f244dff42f18b46c56ef38c57c311673ac"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x42332677ff359c5e8db836d9f5fb54822e39bd5e22340bb9ba975ba1a92be382"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x49d7d2c0b449e5179bc5ccc3b44c6075d9849b5610465f09ea725ddc97723a94"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x64c20fb90d7a003831757cc4c6226f6e4985fc9ecb416b9f684ca0351d967904"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x59cff40de83b52b41bc443d7979510d771c940b9758ca820fe73b5c8d5580934"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x53db2731730c39b04edd875fe3b7c882808285cdbc621d7af4f80dd53ebb71b0"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x1b10bb7a82afce39fa69c3a2ad52f76d76398265344203119b7126d9b46860df"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x561b6012d666bfe179c4dd7f84cdd1531596d3aac7c5700ceb319f91046a63c9"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x0f1e7505ebd91d2fc79c2df7dc98a3bed1b36968ba0405c090d27f6a00b7dfc8"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x2f313faf0d3f6187537a7497a3b43f46797fd6e3f18eb1caff457756b819bb20"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x3a5cbb6de450b481fa3ca61c0ed15bc55cad11ebf0f7ceb8f0bc3e732ecb26f6"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x681d93411bf8ce63f6716aefbd0e24506454c0348ee38fabeb264702714ccf94"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x5178e940f50004312646b436727f0e80a7b8f2e9ee1fdc677c4831a7672777fb"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x3dab54bc9bef688dd92086e253b439d651baa6e20f892b62865527cbca915982"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x4b3ce75311218f9ae905f84eaa5b2b3818448bbf3972e1aad69de321009015d0"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x06dbfb42b979884de280d31670123f744c24b33b410fefd4368045acf2b71ae3"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x068d6b4608aae810c6f039ea1973a63eb8d2de72e3d2c9eca7fc32d22f18b9d3"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x4c5c254589a92a36084a57d3b1d964278acc7e4fe8f69f2955954f27a79cebef"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
		frontend.Variable("0x0000000000000000000000000000000000000000000000000000000000000000"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x6cbac5e1700984ebc32da15b4bb9683faabab55f67ccc4f71d9560b3475a77eb"),
		frontend.Variable("0x4603c403bbfa9a17738a5c6278eaab1c37ec30b0737aa2409fc4898069eb983c"),
		frontend.Variable("0x6894e7e22b2c1d5c70a712a6345ae6b192a9c833a9234c31c56aacd16bc2f100"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x5be2cbbc44053ad08afa4d1eabc7f3d231eea799b93f226e905b7d4d65c58ebb"),
		frontend.Variable("0x58e55f287b453a9808624a8c2a353d528da0f7e713a5c6d0d7711e47063fa611"),
		frontend.Variable("0x366ebfafa3ad381c0ee258c9b8fdfccdb868a7d7e1f1f69a2b5dfcc5572555df"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x45766ab728968c642f90d97ccf5504ddc10518a819ebbcc4d09c3f5d784d67ce"),
		frontend.Variable("0x39678f65512f1ee404db3024f41d3f567ef66d89d044d022e6bc229e95bc76b1"),
		frontend.Variable("0x463aed1d2f1f955e3078be5bf7bfc46fc0eb8c51551906a8868f18ffae30cf4f"),
	}
	round += 1

	rc3[round] = [width]frontend.Variable{
		frontend.Variable("0x21668f016a8063c0d58b7750a3bc2fe1cf82c25f99dc01a4e534c88fe53d85fe"),
		frontend.Variable("0x39d00994a8a5046a1bc749363e98a768e34dea56439fe1954bef429bc5331608"),
		frontend.Variable("0x4d7f5dcd78ece9a933984de32c0b48fac2bba91f261996b8e9d1021773bd07cc"),
	}
}

func init_rc16() {
	round := 0

	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x7ee56a48"),
		koalabear.NewFConst("0x11367045"),
		koalabear.NewFConst("0x12e41941"),
		koalabear.NewFConst("0x7ebbc12b"),
		koalabear.NewFConst("0x1970b7d5"),
		koalabear.NewFConst("0x662b60e8"),
		koalabear.NewFConst("0x3e4990c6"),
		koalabear.NewFConst("0x679f91f5"),
		koalabear.NewFConst("0x350813bb"),
		koalabear.NewFConst("0x00874ad4"),
		koalabear.NewFConst("0x28a0081a"),
		koalabear.NewFConst("0x18fa5872"),
		koalabear.NewFConst("0x5f25b071"),
		koalabear.NewFConst("0x5e5d5998"),
		koalabear.NewFConst("0x5e6fd3e7"),
		koalabear.NewFConst("0x5b2e2660"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x6f1837bf"),
		koalabear.NewFConst("0x3fe6182b"),
		koalabear.NewFConst("0x1edd7ac5"),
		koalabear.NewFConst("0x57470d00"),
		koalabear.NewFConst("0x43d486d5"),
		koalabear.NewFConst("0x1982c70f"),
		koalabear.NewFConst("0x0ea53af9"),
		koalabear.NewFConst("0x61d6165b"),
		koalabear.NewFConst("0x51639c00"),
		koalabear.NewFConst("0x2dec352c"),
		koalabear.NewFConst("0x2950e531"),
		koalabear.NewFConst("0x2d2cb947"),
		koalabear.NewFConst("0x08256cef"),
		koalabear.NewFConst("0x1a0109f6"),
		koalabear.NewFConst("0x1f51faf3"),
		koalabear.NewFConst("0x5cef1c62"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x3d65e50e"),
		koalabear.NewFConst("0x33d91626"),
		koalabear.NewFConst("0x133d5a1e"),
		koalabear.NewFConst("0x0ff49b0d"),
		koalabear.NewFConst("0x38900cd1"),
		koalabear.NewFConst("0x2c22cc3f"),
		koalabear.NewFConst("0x28852bb2"),
		koalabear.NewFConst("0x06c65a02"),
		koalabear.NewFConst("0x7b2cf7bc"),
		koalabear.NewFConst("0x68016e1a"),
		koalabear.NewFConst("0x15e16bc0"),
		koalabear.NewFConst("0x5248149a"),
		koalabear.NewFConst("0x6dd212a0"),
		koalabear.NewFConst("0x18d6830a"),
		koalabear.NewFConst("0x5001be82"),
		koalabear.NewFConst("0x64dac34e"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x5902b287"),
		koalabear.NewFConst("0x426583a0"),
		koalabear.NewFConst("0x0c921632"),
		koalabear.NewFConst("0x3fe028a5"),
		koalabear.NewFConst("0x245f8e49"),
		koalabear.NewFConst("0x43bb297e"),
		koalabear.NewFConst("0x7873dbd9"),
		koalabear.NewFConst("0x3cc987df"),
		koalabear.NewFConst("0x286bb4ce"),
		koalabear.NewFConst("0x640a8dcd"),
		koalabear.NewFConst("0x512a8e36"),
		koalabear.NewFConst("0x03a4cf55"),
		koalabear.NewFConst("0x481837a2"),
		koalabear.NewFConst("0x03d6da84"),
		koalabear.NewFConst("0x73726ac7"),
		koalabear.NewFConst("0x760e7fdf"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x54dfeb5d"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x7d40afd6"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x722cb316"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x106a4573"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x45a7ccdb"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x44061375"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x154077a5"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x45744faa"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x4eb5e5ee"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x3794e83f"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x47c7093c"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x5694903c"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x69cb6299"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x373df84c"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x46a0df58"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x46b8758a"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x3241ebcb"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x0b09d233"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x1af42357"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x1e66cec2"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
		koalabear.NewFConst("0x00000000"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x43e7dc24"),
		koalabear.NewFConst("0x259a5d61"),
		koalabear.NewFConst("0x27e85a3b"),
		koalabear.NewFConst("0x1b9133fa"),
		koalabear.NewFConst("0x343e5628"),
		koalabear.NewFConst("0x485cd4c2"),
		koalabear.NewFConst("0x16e269f5"),
		koalabear.NewFConst("0x165b60c6"),
		koalabear.NewFConst("0x25f683d9"),
		koalabear.NewFConst("0x124f81f9"),
		koalabear.NewFConst("0x174331f9"),
		koalabear.NewFConst("0x77344dc5"),
		koalabear.NewFConst("0x5a821dba"),
		koalabear.NewFConst("0x5fc4177f"),
		koalabear.NewFConst("0x54153bf5"),
		koalabear.NewFConst("0x5e3f1194"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x3bdbf191"),
		koalabear.NewFConst("0x088c84a3"),
		koalabear.NewFConst("0x68256c9b"),
		koalabear.NewFConst("0x3c90bbc6"),
		koalabear.NewFConst("0x6846166a"),
		koalabear.NewFConst("0x03f4238d"),
		koalabear.NewFConst("0x463335fb"),
		koalabear.NewFConst("0x5e3d3551"),
		koalabear.NewFConst("0x6e59ae6f"),
		koalabear.NewFConst("0x32d06cc0"),
		koalabear.NewFConst("0x596293f3"),
		koalabear.NewFConst("0x6c87edb2"),
		koalabear.NewFConst("0x08fc60b5"),
		koalabear.NewFConst("0x34bcca80"),
		koalabear.NewFConst("0x24f007f3"),
		koalabear.NewFConst("0x62731c6f"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x1e1db6c6"),
		koalabear.NewFConst("0x0ca409bb"),
		koalabear.NewFConst("0x585c1e78"),
		koalabear.NewFConst("0x56e94edc"),
		koalabear.NewFConst("0x16d22734"),
		koalabear.NewFConst("0x18e11467"),
		koalabear.NewFConst("0x7b2c3730"),
		koalabear.NewFConst("0x770075e4"),
		koalabear.NewFConst("0x35d1b18c"),
		koalabear.NewFConst("0x22be3db5"),
		koalabear.NewFConst("0x4fb1fbb7"),
		koalabear.NewFConst("0x477cb3ed"),
		koalabear.NewFConst("0x7d5311c6"),
		koalabear.NewFConst("0x5b62ae7d"),
		koalabear.NewFConst("0x559c5fa8"),
		koalabear.NewFConst("0x77f15048"),
	}
	round += 1
	rc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0x3211570b"),
		koalabear.NewFConst("0x490fef6a"),
		koalabear.NewFConst("0x77ec311f"),
		koalabear.NewFConst("0x2247171b"),
		koalabear.NewFConst("0x4e0ac711"),
		koalabear.NewFConst("0x2edf69c9"),
		koalabear.NewFConst("0x3b5a8850"),
		koalabear.NewFConst("0x65809421"),
		koalabear.NewFConst("0x5619b4aa"),
		koalabear.NewFConst("0x362019a7"),
		koalabear.NewFConst("0x6bf9d4ed"),
		koalabear.NewFConst("0x5b413dff"),
		koalabear.NewFConst("0x617e181e"),
		koalabear.NewFConst("0x5e7ab57b"),
		koalabear.NewFConst("0x33ad7833"),
		koalabear.NewFConst("0x3466c7ca"),
	}
}
